# ── EsaSim block ──────────────────────────────────────────────────────
# Robot Lab · Setup (ws-robot-lab-setup) · version 18 · worker block, Python: def run(ctx)
# What the Robot Lab dashboard's buttons do: check the robot and the scenarios, save the ones edited and the robot profile, import a robot from NVIDIA's catalog, train the scenarios in order, or drive o
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-01
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   files       Files (py, xml, json, obj, stl, pt, onnx, md, csv, usd, usda, usdc, usdz, zip) Files · several · The Robot Lab library, the scenarios, the robot and its profile, its motors, the scenes' models, the policies
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   out         Files (json, xml, obj, ply, pt, onnx, csv, md) Project folder · tasks/, robots/<robot>/, actuators/, view/, policies/<scenario>/, tests/, status/: keep it in the project's folder
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   action      select    Action = "Check" of Check | Save | Import | Train | Adopt | Drive
#   scenarios   text      Scenarios, in order = ""
#   edits       textarea  Edits = ""
#   train       text      Train = ""
#   after       text      After = ""
#   start       select    Start = "Continue" of Continue | Start over
#   minutes     number    Minutes each = 0
#   backend     select    Backend = "Auto" of Auto | NVIDIA | CPU
#   sensors     select    Simulator truth in the policy = "warn" of warn | strict | off
#   source      text      Import: source = ""
#   name        text      Import: name = ""
#   show        number    Robots in the views = 3
#   drive_policy text      Drive: policy = ""
#   place       text      Drive: place = ""
#   ground      text      Drive: ground = ""
#   difficulty  select    Drive: difficulty = "medium" of easy | medium | hard
#   speed       number    Drive: top speed = 0.8
#   drive_minutes number    Drive: minutes = 15
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages torch, mujoco>=3.3,<4, mujoco-warp>=3.5,<4, warp-lang, onnx, usd-core, numpy, fast_simplification (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Robot Lab · Setup: what the dashboard's buttons do. One run does one action:

    Check     reads every scenario (task file), builds its robot and scene, writes their 3D scenes and a status file
    Save      writes the scenarios the dashboard edited (Edits), then checks them
    Import    brings a robot from NVIDIA's Isaac Sim catalog (or a USD file or zip in the assets), then checks
    Adopt     copies the scenarios, robot files and policies wired in into its folders (to start a folder from older files)
    Train     trains the scenarios named in Train, in order, each one continuing from the policy of the one before

Everything it makes goes on one output, in folders (tasks/, robots/<robot>/, view/, policies/<scenario>/, status/): keep it in
one folder of the project (such as h1) and the dashboard, the scenario flows and the 3D views find it there.
"""


def _lib(ctx):
    import os
    import sys
    files = [f.path for f in (ctx.inputs.get("files") or [])]
    lib = next((p for p in files if os.path.basename(p) == "rl_task.py"), None)
    if not lib:
        raise RuntimeError("The Robot Lab library is not wired in: connect a Project assets block with lib/*.py to Files.")
    d = os.path.dirname(lib)
    if d not in sys.path:
        sys.path.insert(0, d)
    for m in [k for k in sys.modules if k.startswith("rl_")]:
        del sys.modules[m]
    return files


NVIDIA_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/%s/Isaac/"
RULE = {"sensors": "warn"}      # the project's rule for policies that read simulator truth: warn, strict or off
SENSOR_WORDS = (("d435", "depth camera (RealSense D435)"), ("realsense", "depth camera (RealSense)"), ("camera", "camera"),
                ("mid360", "lidar (Livox MID-360)"), ("lidar", "lidar"), ("imu", "IMU"))


def _get(url, timeout=60):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "EsaSim Robot Lab"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _exists(url):
    import urllib.request
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "EsaSim Robot Lab"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status == 200
    except Exception:      # noqa: BLE001
        return False


def _fetch_tree(ctx, url, folder, log, rl_usd):
    import os
    import posixpath
    from urllib.parse import urljoin, urlparse
    base_dir = posixpath.dirname(urlparse(url).path)
    todo, seen, got, total = [url], set(), [], 0
    while todo:
        u = todo.pop(0)
        if u in seen:
            continue
        seen.add(u)
        rel = posixpath.relpath(urlparse(u).path, base_dir)
        if rel.startswith(".."):
            rel = rel.replace("../", "_up/")
        local = os.path.join(folder, rel)
        os.makedirs(os.path.dirname(local), exist_ok=True)
        try:
            data = _get(u)
        except Exception as e:      # noqa: BLE001
            if u == url:
                raise
            log("  could not fetch %s (%s): left out" % (rel, e))
            continue
        with open(local, "wb") as f:
            f.write(data)
        total += len(data)
        got.append(rel)
        ctx.progress(min(50, 5 + len(got)), "Fetched %d files (%.1f MB)" % (len(got), total / 1e6))
        if local.lower().endswith((".usd", ".usda", ".usdc")):
            try:
                deps = rl_usd.dependencies(local)
            except Exception as e:      # noqa: BLE001
                log("  could not read the references of %s: %s" % (rel, e))
                deps = []
            for d in deps:
                if "://" in d and not d.startswith("http"):
                    continue
                todo.append(urljoin(u, d))
    return got, total


def _import(ctx, files, p, log):
    """the robot from the catalog (or a USD / zip in the assets) into robots/<name>/ and view/"""
    import importlib
    import json
    import os
    import shutil
    rl_usd, rl_viz = [importlib.import_module(m) for m in ("rl_usd", "rl_viz")]
    source = str(p.get("source") or "").strip()
    name = str(p.get("name") or "").strip() or os.path.splitext(os.path.basename(source))[0]
    if not source:
        raise RuntimeError("Import: name the robot in Source (a path of Isaac Sim's catalog, such as Robots/Unitree/H1/h1.usd, a URL, or a USD file or zip in the assets).")
    work = os.path.join(os.getcwd(), "usd_source")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    up = [f for f in files if os.path.basename(f) == os.path.basename(source) and f.lower().endswith((".usd", ".usda", ".usdc", ".usdz", ".zip"))]
    if up and up[0].lower().endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(up[0]) as z:
            z.extractall(work)
        tops = [os.path.join(dp, f) for dp, _, fn in os.walk(work) for f in fn if f.lower().endswith((".usd", ".usda", ".usdc"))]
        tops.sort(key=lambda f: (f.count(os.sep), "payload" in f.lower(), len(f)))
        if not tops:
            raise RuntimeError("%s has no USD file in it." % os.path.basename(source))
        root, origin = tops[0], "the project's assets: " + os.path.basename(source)
    elif up:
        shutil.copy(up[0], work)
        root, origin = os.path.join(work, os.path.basename(up[0])), "the project's assets: " + os.path.basename(source)
    else:
        if source.startswith("http"):
            cands = [source]
        else:
            rel = source.split("Isaac/", 1)[-1].lstrip("/")
            tail = rel.split("/", 1)[1] if "/" in rel else rel
            sub = os.path.splitext(os.path.basename(tail))[0]
            cands = []
            for v in [x.strip() for x in str(p.get("versions") or "6.1, 6.0, 5.1, 5.0, 4.5").split(",") if x.strip()]:
                if rel.startswith("Robots/"):
                    for folder in ("Robots_Multiphysics", "Robot_Multiphysics"):
                        cands.append(NVIDIA_ROOT % v + folder + "/" + os.path.splitext(tail)[0] + ".usda")
                        cands.append(NVIDIA_ROOT % v + folder + "/" + os.path.dirname(tail) + "/" + sub + "/" + sub + ".usda")
                cands.append(NVIDIA_ROOT % v + rel)
        log("Looking for %s on NVIDIA's asset server." % source)
        url = next((c for c in cands if _exists(c)), None)
        if not url:
            raise RuntimeError("%s was not found on NVIDIA's asset server. Check the path in Isaac Sim's asset browser, or upload the USD (or a zip of it) to the project's assets and name it in Source." % source)
        log("Found: %s" % url)
        got, total = _fetch_tree(ctx, url, work, log, rl_usd)
        log("Fetched %d files (%.1f MB)." % (len(got), total / 1e6))
        root, origin = os.path.join(work, os.path.basename(url)), url
    ctx.progress(55, "Converting to MuJoCo")
    out_dir = os.path.join(os.getcwd(), "converted")
    shutil.rmtree(out_dir, ignore_errors=True)
    mjcf, report = rl_usd.convert(root, out_dir, name=name, log=log)
    report["origin"] = origin
    for fn in report["files"]:
        shutil.copy(os.path.join(out_dir, fn), ctx.output("out", "robots/%s/%s" % (name, fn)))
    with open(ctx.output("out", "robots/%s/%s.import.json" % (name, name)), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    import mujoco
    m = mujoco.MjModel.from_xml_path(mjcf)
    rf, _ = rl_viz.robot_file(m, name=name)
    with open(ctx.output("out", "view/%s.robot.json" % name), "w", encoding="utf-8") as f:
        json.dump(rf, f, separators=(",", ":"))
    # the new robot's files join the inputs, for the check that follows
    return [os.path.join(out_dir, fn) for fn in report["files"]], report


def _sensors(mjm):
    import mujoco
    out = []
    for b in range(1, mjm.nbody):
        nm = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        for w, what in SENSOR_WORDS:
            if w in nm.lower():
                par = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, int(mjm.body_parentid[b])) or ""
                out.append({"link": nm, "on": par, "kind": what})
                break
    return out


def _check(ctx, files, names, show, preview, log):
    """every scenario checked; scenes written; a status file for the dashboard"""
    import importlib
    import json
    import os
    import time
    rl_task, rl_train, rl_viz, rl_model, rl_policy = [importlib.import_module(m) for m in ("rl_task", "rl_train", "rl_viz", "rl_model", "rl_policy")]
    tasks = {os.path.basename(p)[:-10]: p for p in files if p.endswith(".task.json")}
    order = [n for n in names if n in tasks] + sorted(n for n in tasks if n not in names)
    status = {"format": "esasim.robot-lab-status/1", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "scenarios": [], "robot": None}
    first = None
    for i, n in enumerate(order):
        ctx.progress(60 + 35 * i / max(1, len(order)), "Checking " + n)
        row = {"name": n, "file": n + ".task.json", "ok": False}
        try:
            notes = []
            with open(tasks[n], encoding="utf-8") as f:
                task = rl_task.load(f.read(), files=files, rule=RULE["sensors"], log=notes.append)
            if notes:
                row["notes"] = notes
            env, label, mjm = rl_train.setup(task, files, 2, "cpu", train=False, seed=1, log=lambda *a: None)
            rl_viz.write_view(_Out(ctx), task, mjm, show, terrain=getattr(env, "terrain_src", None))
            row.update(ok=True, description=task.get("description"), policy_inputs=env.obs_dims["policy"], critic_inputs=env.obs_dims.get("critic"),
                       actions=env.na, rewards=[{"name": r.get("name") or r["term"], "weight": r.get("weight", 1.0)} for r, _, _ in env.rewards],
                       terrain=({"rows": env.terrain.L["rows"], "cols": env.terrain.L["cols"], "kinds": sorted(set(env.terrain.kinds))} if env.terrain is not None else None),
                       minutes=task["training"].get("minutes"), digest=rl_task.digest(task))
            if status["robot"] is None:
                info = rl_model.describe(mjm)
                status["robot"] = {"file": task["robot"]["file"], "mass_kg": info["mass_kg"], "dof": info["dof"],
                                   "joints": env.joint_names, "base": mjm.body(env.base_body).name, "floating": env.floating,
                                   "sensors": _sensors(mjm), "observation_layout": rl_policy.obs_layout(env)}
            if first is None:
                first = (task, env)
            log("%s: valid, %d policy inputs, %d joints, %d reward terms%s." % (n, env.obs_dims["policy"], env.na, len(env.rewards),
                                                                              ", terrain %d × %d" % (env.terrain.L["rows"], env.terrain.L["cols"]) if env.terrain is not None else ""))
        except Exception as e:      # noqa: BLE001
            row["problem"] = str(e)
            log("%s: %s" % (n, e))
        status["scenarios"].append(row)
    dims = {(s.get("policy_inputs"), s.get("actions")) for s in status["scenarios"] if s["ok"]}
    status["chain_ok"] = len(dims) <= 1
    with open(ctx.output("out", "status/setup.json"), "w", encoding="utf-8") as f:
        json.dump(status, f, indent=1)
    if preview and first:
        task, _ = first
        env, label, mjm = rl_train.setup(task, files, min(3, show), "cpu", train=False, seed=1, log=lambda *a: None)
        _, qadr = rl_viz.robot_file(mjm)
        poser = rl_viz.Poser(env, qadr, k=env.n, hz=25, ctx=ctx)
        rl_viz.status(ctx, "%s, in its default pose" % task.get("name"))
        env.reset_all()
        for _ in range(int(preview * 25)):
            poser.live(force=True)
            time.sleep(0.04)
    return status


class _Out:
    """a ctx whose outputs go into folders of the one output (view/, policies/<scenario>/)"""

    def __init__(self, ctx, scenario=None, stage=None, stages=None, queue=None):
        self.ctx, self.scn, self.stage, self.stages, self.queue = ctx, scenario, stage, stages, queue

    def output(self, port, name):
        if port == "view":
            return self.ctx.output("out", "view/" + name)
        if port == "curve":
            return self.ctx.output("out", "policies/%s/training.csv" % self.scn)
        if port in ("policy", "replay"):
            return self.ctx.output("out", "policies/%s/%s" % (self.scn, name))
        return self.ctx.output("out", "%s/%s" % (port, name))

    def log(self, *a):
        self.ctx.log(*a)

    def progress(self, p, note=""):
        if self.stage is None:
            return self.ctx.progress(p, note)
        self.ctx.progress((self.stage + p / 100.0) * 100.0 / self.stages, "%s (%d of %d): %s" % (self.scn, self.stage + 1, self.stages, note))

    def telemetry(self, ch, d):
        if ch == "train" and isinstance(d, dict):
            d = dict(d, scenario=self.scn, stage=(self.stage or 0) + 1, stages=self.stages or 1)
            if self.queue:
                d["queue"] = list(self.queue)      # the whole line of this run, so views can show what waits
        if ch in ("robots", "ground", "plan") and isinstance(d, dict) and self.scn and not d.get("scenario"):
            d = dict(d, scenario=self.scn)
        if ch == "status" and isinstance(d, dict) and self.scn:
            d = dict(d, text="%s · %s" % (self.scn, d.get("text", "")))
        self.ctx.telemetry(ch, d)

    def messages(self, ch):
        return self.ctx.messages(ch) if hasattr(self.ctx, "messages") else []

    def time_left(self):
        return self.ctx.time_left() if hasattr(self.ctx, "time_left") else None


def _train(ctx, files, names, p, log):
    """the scenarios in order, each continuing from the one before; the first from its own kept policy, if asked"""
    import importlib
    import json
    import os
    rl_task, rl_train = [importlib.import_module(m) for m in ("rl_task", "rl_train")]
    tasks = {os.path.basename(f)[:-10]: f for f in files if f.endswith(".task.json")}
    missing = [n for n in names if n not in tasks]
    if missing:
        raise RuntimeError("Train: no scenario called %s." % ", ".join(missing))
    start = str(p.get("start") or "continue").lower()
    prev = None
    if start.startswith("continue"):
        # the policy the scenario before the first one made (or the first one's own, to go on with it)
        before = p.get("after") or None
        for cand in ([before] if before else []) + [names[0]]:
            hit = next((f for f in files if os.path.basename(f) == "%s.policy.pt" % cand), None)
            if hit:
                prev = hit
                break
    minutes = p.get("minutes") or None
    results = []
    for i, n in enumerate(names):
        with open(tasks[n], encoding="utf-8") as f:
            task = rl_task.load(f.read(), files=files, rule=RULE["sensors"], log=log)
        log("Scenario %d of %d: %s%s." % (i + 1, len(names), n, (", continuing from " + os.path.basename(prev)) if prev else ", from a new policy"))
        sub = _Out(ctx, n, i, len(names), names)
        ov = {"minutes": minutes, "backend": str(p.get("backend") or "auto").lower(), "show": int(p.get("show") or 3)}
        r = rl_train.train(sub, task, files, ov, start_from=prev)
        prev = ctx.output("out", "policies/%s/policy.pt" % n)
        r["scenario"] = n
        # does the new policy go where it is told, and stand when told to stand? (on the scenario's own ground)
        cmds = task.get("commands") or {}
        # (only scenarios that ask the robot to move: g1-getup's commands are always 'stand', so there is nothing to follow)
        if cmds.get("lin_x") and float(cmds.get("still_share", 0.0)) < 1.0 and os.path.exists(prev):
            try:
                dr = importlib.import_module("rl_directions").run(ctx, task, files, prev, {"backend": "cpu"}, log=log)
                with open(ctx.output("out", "policies/%s/directions.json" % n), "w", encoding="utf-8") as f:
                    json.dump(dr, f, indent=1)
                r["directions"] = {"passed": dr["passed"], "failed": dr["failed"]}
            except Exception as e:      # noqa: BLE001  (the test must not lose the training)
                log("The directions test could not run: %s" % e)
        results.append(r)
        with open(ctx.output("out", "status/train.json"), "w", encoding="utf-8") as f:
            json.dump({"format": "esasim.robot-lab-train/1", "results": results}, f, indent=1)
        if r.get("skip_rest") and i + 1 < len(names):
            log("Stopped on request after %s: %s not trained this time." % (n, ", ".join(names[i + 1:])))
            break
    return results


def run(ctx):
    import json
    import os
    files = _lib(ctx)
    p = ctx.params
    log = ctx.log
    action = str(p.get("action") or "Check").strip().lower()
    RULE["sensors"] = str(p.get("sensors") or "warn").strip().lower()
    names = [x.strip() for x in str(p.get("scenarios") or "").split(",") if x.strip()]
    show = int(p.get("show") or 3)
    if action.startswith("save"):
        import importlib
        rl_task = importlib.import_module("rl_task")
        try:
            edits = json.loads(str(p.get("edits") or "{}"))
        except ValueError as e:
            raise RuntimeError("Edits is not JSON: %s" % e)
        if not isinstance(edits, dict) or not edits:
            raise RuntimeError("Save: nothing to save (Edits is empty).")
        problems = []
        prof = edits.pop("__profile__", None)
        if prof is not None:
            # the robot profile: kept where it was read from, below the project folder (robots/<robot>/<robot>.profile.json)
            pp = str((prof or {}).get("path") or "")
            body = (prof or {}).get("profile")
            rel = pp[pp.index("robots/"):] if "robots/" in pp else ""
            if not rel.endswith(".profile.json") or ".." in rel:
                problems.append("robot profile: it must be a robots/<robot>/<robot>.profile.json file (got %s)" % (pp or "no path"))
            elif not isinstance(body, dict) or body.get("format") != "esasim.robot-profile/1":
                problems.append("robot profile: its format must be esasim.robot-profile/1")
            else:
                ppath = ctx.output("out", rel)
                with open(ppath, "w", encoding="utf-8") as f:
                    json.dump(body, f, indent=1, ensure_ascii=False)
                files = [x for x in files if os.path.basename(x) != os.path.basename(rel)] + [ppath]
                log("Saved the robot profile (%s)." % rel)
        acts = edits.pop("__actuators__", None) or {}
        if acts:
            # motor models: kept in the project folder's actuators/ (one <id>.actuator.json each), checked first
            rl_actuator = importlib.import_module("rl_actuator")
            for ap, body in acts.items():
                fn = os.path.basename(str(ap))
                if not fn.endswith(".actuator.json") or ".." in str(ap):
                    problems.append("motor %s: it must be an actuators/<id>.actuator.json file" % ap)
                    continue
                bad = rl_actuator.problems(body if isinstance(body, dict) else {})
                if bad:
                    problems.append("motor %s: %s" % (fn, "; ".join(bad)))
                    continue
                apath = ctx.output("out", "actuators/" + fn)
                with open(apath, "w", encoding="utf-8") as f:
                    json.dump(body, f, indent=1, ensure_ascii=False)
                files = [x for x in files if os.path.basename(x) != fn] + [apath]
                log("Saved the motor %s (actuators/%s)." % (body.get("name") or body.get("id"), fn))
        for n, task in edits.items():
            n = os.path.basename(str(n)).replace(".task.json", "")
            try:
                rl_task.load(json.dumps(task), files=files, rule=RULE["sensors"])
            except ValueError as e:
                problems.append("%s: %s" % (n, e))
                continue
            path = ctx.output("out", "tasks/%s.task.json" % n)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(task, f, indent=1, ensure_ascii=False)
            files = [x for x in files if os.path.basename(x) != n + ".task.json"] + [path]
            log("Saved %s." % n)
        if problems:
            raise RuntimeError("Not saved:\n- " + "\n- ".join(problems))
        _check(ctx, files, names, show, 0, log)
        return {"action": "save", "saved": list(edits) + (["robot profile"] if prof is not None else []) + ["motor " + os.path.basename(k) for k in acts]}
    if action.startswith("import"):
        new, report = _import(ctx, files, p, log)
        files = [x for x in files if os.path.basename(x) not in {os.path.basename(y) for y in new}] + new
        st = _check(ctx, files, names, show, 2, log)
        return {"action": "import", "robot": report["mjcf"], "joints": report["joints"], "scenarios_ok": sum(1 for s in st["scenarios"] if s["ok"])}
    if action.startswith("adopt"):
        # the scenarios and robot files wired in, copied into this block's folders (tasks/, robots/<robot>/), then checked
        import re
        import shutil
        tasks = [x for x in files if x.endswith(".task.json") and (not names or os.path.basename(x)[:-10] in names)]
        stems = set()
        for x in tasks:
            shutil.copyfile(x, ctx.output("out", "tasks/" + os.path.basename(x)))
            with open(x, encoding="utf-8") as f:
                rf = (json.load(f).get("robot") or {}).get("file")
            if rf:
                stems.add(os.path.splitext(os.path.basename(rf))[0])
        moved = 0
        for stem in stems:
            pat = re.compile(r"^(%s([.-].*)?|visuals(_\d+)?\.obj)$" % re.escape(stem))
            for x in files:
                if pat.match(os.path.basename(x)):
                    shutil.copyfile(x, ctx.output("out", "robots/%s/%s" % (stem, os.path.basename(x))))
                    moved += 1
        pols = []
        for x in files:      # a policy: card.json with policy.pt beside it (one Project assets block per policy folder)
            if os.path.basename(x) != "card.json":
                continue
            d = os.path.dirname(x)
            try:
                with open(x, encoding="utf-8") as f:
                    tn = (json.load(f).get("task") or {}).get("name")
            except (OSError, ValueError):
                tn = None
            if not tn or not os.path.exists(os.path.join(d, "policy.pt")):
                continue
            for fn in os.listdir(d):
                if fn in ("card.json", "policy.pt", "policy.onnx", "README.md", "training.csv"):
                    shutil.copyfile(os.path.join(d, fn), ctx.output("out", "policies/%s/%s" % (tn, fn)))
            shutil.copyfile(os.path.join(d, "policy.pt"), ctx.output("out", "policies/%s/%s.policy.pt" % (tn, tn)))
            shutil.copyfile(x, ctx.output("out", "policies/%s/%s.card.json" % (tn, tn)))
            pols.append(tn)
        log("Adopted %d scenarios, %d robot files (%s) and %d policies (%s)." % (len(tasks), moved, ", ".join(sorted(stems)), len(pols), ", ".join(pols)))
        _check(ctx, files, names, show, 0, log)
        return {"action": "adopt", "scenarios": len(tasks), "robot_files": moved, "policies": pols}
    if action.startswith("drive"):
        # one robot, driven by hand from the dashboard's Test tab: the policy of one scenario, in the world of another
        import importlib
        pol_name = str(p.get("drive_policy") or "").strip()
        place = str(p.get("place") or pol_name).strip()
        ctx.telemetry("drive", {"loading": "Building the robot and %s in MuJoCo" % (place or "the scene")})      # (the Test tab shows the step)
        rl_task, rl_drive = importlib.import_module("rl_task"), importlib.import_module("rl_drive")
        tasks = {os.path.basename(f)[:-10]: f for f in files if f.endswith(".task.json")}
        if place not in tasks:
            raise RuntimeError("Drive: no scenario called %s to drive in (the scenarios: %s)." % (place, ", ".join(sorted(tasks))))
        pol = next((f for f in files if os.path.basename(f) == "%s.policy.pt" % pol_name), None)
        if not pol:
            raise RuntimeError("Drive: %s has no trained policy yet: train it first (Training)." % (pol_name or "the scenario"))
        with open(tasks[place], encoding="utf-8") as f:
            task = rl_task.load(f.read(), files=files, rule="off", log=None)
        summary = rl_drive.drive(ctx, task, files, pol, {"ground": p.get("ground"), "difficulty": p.get("difficulty"), "speed": p.get("speed"),
                                                        "minutes": p.get("drive_minutes") or 15,
                                                        # (a fall: the robot's getting-up policy takes over, when it has one)
                                                        "getup_policy": next((f for f in files if os.path.basename(f).endswith("-getup.policy.pt")), None),
                                                        # (one robot: MuJoCo on the CPU keeps it at real time; a GPU pays a wait on every small step)
                                                        "backend": "cpu" if str(p.get("backend") or "auto").lower() == "auto" else str(p.get("backend")).lower()})
        return {"action": "drive", "policy": pol_name, "place": place, "summary": summary.get("words")}
    if action.startswith("direction"):
        # the directions test of a trained policy, on the ground of a scenario (its own when no place is given)
        import importlib
        rl_task = importlib.import_module("rl_task")
        pol_name = str(p.get("drive_policy") or "").strip()
        place = str(p.get("place") or pol_name).strip()
        tasks = {os.path.basename(f)[:-10]: f for f in files if f.endswith(".task.json")}
        pol = next((f for f in files if os.path.basename(f) == "%s.policy.pt" % pol_name), None)
        if place not in tasks or not pol:
            raise RuntimeError("Directions: name a trained policy (Drive: policy) and a scenario to test it on (Drive: place).")
        with open(tasks[place], encoding="utf-8") as f:
            task = rl_task.load(f.read(), files=files, rule="off", log=None)
        dr = importlib.import_module("rl_directions").run(ctx, task, files, pol, {"backend": "cpu"}, log=log)
        with open(ctx.output("out", "tests/directions/%s-on-%s.json" % (pol_name, place)), "w", encoding="utf-8") as f:
            json.dump(dr, f, indent=1)
        return {"action": "directions", "policy": pol_name, "place": place, "passed": dr["passed"], "failed": dr["failed"]}
    if action.startswith("train"):
        todo = [x.strip() for x in str(p.get("train") or "").split(",") if x.strip()] or names
        if not todo:
            raise RuntimeError("Train: name the scenarios to train, in order.")
        res = _train(ctx, files, todo, p, log)
        _check(ctx, files, names, show, 0, log)
        return {"action": "train", "trained": [r["scenario"] for r in res], "scores": [r["score"] for r in res]}
    st = _check(ctx, files, names, show, 4, log)
    bad = [s for s in st["scenarios"] if not s["ok"]]
    if bad:
        raise RuntimeError("%d scenario%s with problems: %s" % (len(bad), "" if len(bad) == 1 else "s", "; ".join("%s: %s" % (s["name"], s["problem"]) for s in bad)))
    return {"action": "check", "scenarios": len(st["scenarios"])}
