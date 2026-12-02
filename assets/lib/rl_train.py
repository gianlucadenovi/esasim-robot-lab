"""Robot Lab · training a task with PPO: the loop the Train block runs.

    result = train(ctx, task, files, overrides)

ctx is the EsaSim block context (log, progress, telemetry, output, messages, time_left); a small stand-in lets the same
loop run in tests. What it writes:
    policy/   policy.pt (checkpoint), policy.onnx, card.json, README.md
    curve/    training.csv: one row every few seconds (score, success, learning, gait, every reward term)
    replay/   replay.json: the best recent attempt of robot 0, for the 3D view
"""
import collections
import math
import json
import os
import time

import rl_env
import rl_model
import rl_policy
import rl_ppo
import rl_sim
import rl_task
import rl_viz


def setup(task, files, n, backend="auto", train=True, seed=1, log=print):
    """(env, sim label, model): the task's robots on this worker's best backend"""
    mjm, extra = rl_model.build(task, files, rl_task.needs(task), log)
    ctrl_dt = 1.0 / float(task["control"]["rate_hz"])
    n_sub = max(1, int(round(ctrl_dt / float(mjm.opt.timestep))))
    tr = task["training"]
    scene = task.get("scene") or {}
    # contacts per robot, for MuJoCo Warp: a robot on the terrain makes at most ~16 (feet, and its body when it falls);
    # MuJoCo Warp sizes its collision buffers by this times the robots, so more only costs GPU memory
    ncon = int(scene.get("max_contacts") or (48 if extra.get("terrain") else 96))
    sim, label = rl_sim.make_sim(mjm, n, n_sub, backend, log=log, cpu_max=int(tr.get("cpu_environments_max") or 512),
                                 nconmax=ncon, njmax=int(scene.get("max_constraints") or 5 * ncon))
    env = rl_env.RobotEnv(task, sim, mjm, train=train, seed=seed, log=log, terrain=extra.get("terrain"), drive=extra.get("drive"))
    env.terrain_src = extra.get("terrain")
    return env, label, mjm


def environments(task, want=None):
    v = want if want not in (None, "", "auto") else task["training"].get("environments")
    if v in (None, "", "auto"):
        try:
            import torch
            return 4096 if torch.cuda.is_available() else 256
        except Exception:      # noqa: BLE001
            return 256
    return max(1, int(v))


class Gait:
    """how the robots walk: how high swinging feet rise (cm above where they rest when standing), how long a step lasts
    (s), steps a second, whether the feet take turns (a biped: left, right, left), how fast the feet slide while they are
    down; over the robots asked to move, since the last look. verdict() says whether that is a walk."""

    def __init__(self, env, bodies):
        import mujoco
        import torch
        self.e, self.b = env, list(bodies)
        d = mujoco.MjData(env.m)
        d.qpos[:] = env.q0.cpu().numpy()
        mujoco.mj_kinematics(env.m, d)
        self.rest = torch.tensor([float(d.xpos[env.body_id(b)][2]) for b in self.b], device=env.dev)
        k = len(self.b)
        self.top = torch.zeros(env.n, k, device=env.dev)
        self.air = torch.zeros(env.n, k, device=env.dev)
        self.lastfoot = torch.full((env.n,), -1, dtype=torch.long, device=env.dev)
        self.lastpos, self.lastc = None, None
        self.last = None
        self._zero()

    def _zero(self):
        import torch
        z = lambda: torch.zeros((), device=self.e.dev)   # noqa: E731   (sums kept on the device: no wait for the GPU each step)
        self.lift, self.time, self.k, self.alt, self.same, self.slip, self.contact, self.moving = z(), z(), z(), z(), z(), z(), z(), z()

    def step(self, done):
        import torch
        e = self.e
        c = e.body_contacts(self.b, "floor")
        pos = torch.stack([e.body_pos(b) for b in self.b], 1)
        h = pos[..., 2] - e.ground_under(pos[..., 0], pos[..., 1]) - self.rest
        mv = (e.cmd[:, :2].norm(dim=-1) > 0.1)
        landed = c & (self.air > 0.05)
        lm = landed & mv.unsqueeze(-1)
        self.lift += (self.top * landed).sum()
        self.time += (self.air * landed).sum()
        self.k += lm.sum()
        if len(self.b) == 2:          # a biped's feet take turns: the foot that lands is not the one that landed before
            for j in (0, 1):
                lj = lm[:, j]
                prev = self.lastfoot
                self.alt += (lj & (prev >= 0) & (prev != j)).sum()
                self.same += (lj & (prev == j)).sum()
                self.lastfoot = torch.where(landed[:, j], torch.full_like(prev, j), self.lastfoot)
        if self.lastpos is not None:
            both = c & self.lastc & mv.unsqueeze(-1)
            v = (pos[..., :2] - self.lastpos).norm(dim=-1) / e.ctrl_dt
            self.slip += (v * both).sum() * e.ctrl_dt
            self.contact += both.sum() * e.ctrl_dt
        self.moving += mv.sum() * e.ctrl_dt
        self.lastpos, self.lastc = pos[..., :2].clone(), c.clone()
        self.top = torch.where(c, torch.zeros_like(self.top), torch.maximum(self.top, h))
        self.air = torch.where(c, torch.zeros_like(self.air), self.air + e.ctrl_dt)
        if bool(done.any()):
            self.top[done] = 0.0
            self.air[done] = 0.0
            self.lastfoot[done] = -1
            self.lastc[done] = False

    def take(self):
        lift, tm, k, alt, same, slip, contact, moving = (float(x) for x in (self.lift, self.time, self.k, self.alt, self.same, self.slip, self.contact, self.moving))
        if k == 0:
            out = {"lift_cm": 0.0, "step_s": 0.0, "steps": 0}
        else:
            out = {"lift_cm": round(100.0 * lift / k, 1), "step_s": round(tm / k, 3), "steps": int(k)}
        if moving > 1.0:
            out["steps_per_s"] = round(k / moving, 2)
        if alt + same > 0:
            out["alternate_pct"] = round(100.0 * alt / (alt + same), 1)
        if contact > 0.5:
            out["slip_cm_s"] = round(100.0 * slip / contact, 1)
        v = verdict(out)
        if v is not None:
            out["walks"], out["problems"] = v
            self.last = out
        self._zero()
        return out


def verdict(g):
    """(walks, problems) from Gait.take(): None when there is too little to say"""
    if not g or g.get("steps_per_s") is None:
        return None
    probs = []
    sps = g["steps_per_s"]
    if sps > 3.5:
        probs.append("%.1f steps a second: the feet tap or shuffle (a walk takes 1.2 to 3)" % sps)
    elif sps < 0.8:
        probs.append("%.1f steps a second: it hardly steps" % sps)
    alt = g.get("alternate_pct")
    if alt is not None and alt < 80:
        probs.append("the feet take turns in only %.0f%% of steps: one foot leads, the other follows" % alt)
    sl = g.get("slip_cm_s")
    if sl is not None and sl > 10:
        probs.append("the feet slide %.0f cm/s while they are down" % sl)
    if g.get("lift_cm") is not None and g.get("steps") and g["lift_cm"] < 3:
        probs.append("the feet rise only %.1f cm" % g["lift_cm"])
    return (not probs, probs)


# training.csv: one row every few seconds (the same as the live rows), then one column per reward term (r_<name>)
CURVE_HEAD = ["minutes", "iteration", "steps", "score", "success_pct", "time_to_success_s", "return", "steps_per_s", "assist",
              "std", "kl", "lr", "speed_pct", "gait_steps_per_s", "alternate_pct", "slip_cm_s", "lift_cm", "step_s", "walks", "terrain_row"]


def _send_plan(ctx, task, env, n, label, minutes, seed, od, cd, na, start_from, steps_done):
    """what this training uses, as it runs (after the run's overrides): on the live channel "plan", for the dashboard"""
    if not hasattr(ctx, "telemetry"):
        return
    try:
        tr = dict(task.get("training") or {})
        tr.update({"minutes": round(minutes, 1), "environments": n, "seed": seed})
        rew = [{"name": r.get("name") or r["term"], "term": r["term"], "weight": r.get("weight"),
                "params": {k: v for k, v in (r.get("params") or {}).items() if isinstance(v, (int, float, str, bool)) or (isinstance(v, (list, dict)) and len(json.dumps(v, default=str)) < 200)}}
               for r, _, _ in env.rewards]
        sc = task.get("scene") or {}
        plan = {"scenario": task.get("name"), "description": task.get("description"), "device": label, "robots": n, "joints": na,
                "inputs": {"policy": od, "critic": cd}, "observations": task.get("observations") if isinstance(task.get("observations"), str) else None,
                "training": tr, "rewards": rew, "commands": task.get("commands"), "terrain": sc.get("terrain"),
                "events": {k: [e.get("term") if isinstance(e, dict) else str(e) for e in (v or [])] for k, v in (task.get("events") or {}).items()} if isinstance(task.get("events"), dict) else None,
                "terminations": [(t.get("name") or t.get("term")) if isinstance(t, dict) else str(t) for t in (task.get("terminations") or [])],
                "curriculum": [c.get("term") if isinstance(c, dict) else str(c) for c in (task.get("curriculum_terms") or [])], "success": task.get("success"),
                "from": os.path.basename(start_from) if start_from else None, "steps_before_m": round(steps_done / 1e6, 1)}
        data = json.dumps(plan, default=str)
        if len(data) > 55000:
            for r in plan["rewards"]:
                r["params"] = {}
        ctx.telemetry("plan", json.loads(json.dumps(plan, default=str)))
    except Exception as e:      # noqa: BLE001   (the training goes on without it)
        ctx.log("The settings could not be sent to the dashboard: %s" % e)


def _send_ground(ctx, env, k, scenario=None):
    """the ground under the robots the 3D view shows (a terrain: the columns of tiles they are on), as a height field
    every 10 cm on the live channel "ground": heights in cm, little-endian int16, base64; in bands of rows (part of
    parts) that each fit one live item"""
    src = getattr(env, "terrain_src", None)
    if not src or not hasattr(ctx, "telemetry"):
        return
    try:
        import base64
        import numpy as np
        _, H, lay = src
        res = float(lay["res"])
        per = int(round(lay["tile"] / res))
        nb = int(round((-lay["x0"]) / res))
        cols = list(range(min(max(1, int(k)), int(lay["cols"]))))
        c0 = max(0, min(cols) * per)
        c1 = min(H.shape[1] - 1, nb + (max(cols) + 1) * per + nb)
        step = max(1, int(round(0.1 / res)))
        sub = np.asarray(H)[0::step, c0:c1 + 1:step]
        h = np.clip(np.round(sub * 100.0), -32000, 32000).astype("<i2")
        ny, nx = h.shape
        band = max(2, int(16000 // max(1, nx)))      # rows a part (about 43 KB of base64; a live item holds 60 KB)
        starts = list(range(0, ny, band - 1))        # (bands share their edge row: no gaps between them)
        for i, r0 in enumerate(starts):
            part = h[r0:r0 + band]
            ctx.telemetry("ground", {"scenario": scenario, "x0": round(float(lay["x0"]) + c0 * res, 4), "y0": round(float(lay["y0"]) + r0 * res * step, 4), "res": round(res * step, 4),
                                     "nx": int(nx), "ny": int(part.shape[0]), "part": i + 1, "parts": len(starts), "cm": base64.b64encode(part.tobytes()).decode("ascii")})
            if r0 + band >= ny:
                break
    except Exception as e:      # noqa: BLE001
        ctx.log("The ground could not be sent to the dashboard: %s" % e)


def train(ctx, task, files, overrides=None, start_from=None):
    import torch
    ov = overrides or {}
    tr = task["training"]
    seed = int(ov.get("seed") or tr.get("seed") or 1)
    torch.manual_seed(seed)
    minutes = float(ov.get("minutes") or tr.get("minutes") or 30)
    n = environments(task, ov.get("environments"))
    env, label, mjm = setup(task, files, n, ov.get("backend") or tr.get("backend") or "auto", True, seed, ctx.log)
    n = env.n
    dev = env.dev
    od, cd, na = env.obs_dims["policy"], env.obs_dims.get("critic", env.obs_dims["policy"]), env.na
    algo = rl_ppo.PPO(torch, dev, n, od, cd, na, horizon=int(tr["horizon"]), lr=float(tr["learning_rate"]), gamma=float(tr["gamma"]),
                      lam=float(tr["lam"]), clip=float(tr["clip"]), epochs=int(tr["epochs"]), minibatches=int(tr["minibatches"]),
                      entropy=float(tr["entropy"]), desired_kl=float(tr["desired_kl"]), schedule=str(tr["schedule"]),
                      hidden=tuple(int(h) for h in tr["hidden"]), init_std=float(tr["init_std"]))
    digest = rl_task.digest(task)
    steps_done = 0
    if start_from:
        st = torch.load(start_from, map_location=dev, weights_only=False)
        if st.get("format") != rl_policy.FORMAT:
            raise ValueError("%s is not a Robot Lab policy." % os.path.basename(start_from))
        if int(st["act_dim"]) != na:
            raise ValueError("The policy drives %d joints, the task's robot %d: it cannot continue here." % (st["act_dim"], na))
        algo.load(st)
        steps_done = int(st.get("steps") or 0)
        for c, cs in zip(env.curriculum, st.get("curriculum") or []):
            c.load(cs)
        ctx.log("Continuing from %s (score %.0f%%, %.0f million steps of experience)." % (os.path.basename(start_from), float(st.get("score") or 0), steps_done / 1e6))
    left = ctx.time_left() if hasattr(ctx, "time_left") else None
    if left is not None and left / 60.0 - 3.0 < minutes:
        cut = max(1.0, left / 60.0 - 3.0)
        ctx.log("The run stops in %.0f minutes (Stop after): learning ends after %.0f minutes so the policy is kept." % (left / 60.0, cut))
        minutes = cut
    ctx.log("Task %s (%s): %d robots on %s, %d joints, %d inputs to the policy (%d to the critic), %.0f Hz, up to %.0f minutes." % (
        task.get("name"), digest, n, label, na, od, cd, 1.0 / env.ctrl_dt, minutes))
    show = int(ov.get("show") if ov.get("show") is not None else 4)
    rf, qadr = rl_viz.write_view(ctx, task, mjm, show, terrain=getattr(env, "terrain_src", None))
    poser = rl_viz.Poser(env, qadr, k=show, hz=float(ov.get("view_hz") or 3), ctx=ctx)
    rl_viz.status(ctx, "Getting ready: %d robots on %s" % (n, label))
    t_setup = time.time()
    env.startup()
    if env.ev_startup:
        ctx.log("Startup events done in %.0f s." % (time.time() - t_setup))
    env.reset_all()
    obs = env.observe()
    ch = ov.get("channel") or "train"
    curve = open(ctx.output("curve", "training.csv"), "w", encoding="utf-8")
    term_names = [r.get("name") or r["term"] for r, _, _ in env.rewards]
    curve.write(",".join(CURVE_HEAD + ["r_" + t for t in term_names]) + "\n")
    _send_plan(ctx, task, env, n, label, minutes, seed, od, cd, na, start_from, steps_done)
    _send_ground(ctx, env, show, task.get("name"))
    hist = collections.deque(maxlen=max(300, min(4000, n)))       # finished, counted attempts: (success, seconds to success, return)
    term_sum = {t: 0.0 for t in term_names}
    term_cnt = 0
    # walking tasks: the feet to watch, and how well the commanded speed is kept (it counts in the score)
    feet = next((p.get("bodies") for r, _, p in env.rewards if r["term"] in ("feet_air_time", "feet_clearance", "feet_slide") and p.get("bodies")), None)
    gait = Gait(env, feet) if feet else None
    tracks = "track_lin_vel_xy" in [r["term"] for r, _, _ in env.rewards] and bool(task.get("commands"))
    track_win = collections.deque(maxlen=50)
    import rl_actuator
    motor_groups = rl_actuator.groups_of(task)
    last_motors = None
    track_sum, track_cnt = 0.0, 0
    t_start, last_tel = time.time(), 0.0
    # a row every 2 s, or fewer for long trainings (about 1800 rows a scenario: the run keeps 20000 live items)
    row_every = max(2.0, minutes * 60.0 / 1800.0)
    # the robots' poses go out only while someone watches (the dashboard says so every few seconds)
    watched_until = 0.0
    it, best, stop_reason, skip_rest = 0, -1.0, "time", False
    ckpt = os.path.join(os.getcwd(), "policy_checkpoint.pt")
    rec, best_rec, best_rec_score = [], None, -1e9

    def rate():
        return sum(h[0] for h in hist) / len(hist) if hist else 0.0

    def score():
        if len(hist) < 100:
            return 0.0
        pen = max([c.penalty() for c in env.curriculum if hasattr(c, "penalty")] or [0.0])
        # on a terrain with levels, success counts by how hard the ground is: the robots' mean row, as a share of the rows
        fac = float(env.terrain.row.float().mean() + 1.0) / env.terrain.L["rows"] if env.terrain is not None and any(hasattr(c, "on_reset") for c in env.curriculum) else 1.0
        # walking: success counts only as far as the commanded speed is kept
        spd = (sum(track_win) / len(track_win)) if tracks and track_win else 1.0
        # and only half as far when the gait is not a walk (feet shuffling, one foot leading, feet sliding)
        g = gait.last if (gait is not None and tracks) else None
        gw = 0.5 if (g is not None and not g.get("walks", True)) else 1.0
        return 100.0 * rate() * (1.0 - pen) * fac * spd * gw

    def save(note):
        st = algo.state()
        st.update({"format": rl_policy.FORMAT, "task": task.get("name"), "task_digest": digest, "obs_dim": od, "priv_dim": cd, "act_dim": na,
                   "score": score(), "success_pct": 100.0 * rate(), "note": note, "steps": steps_done, "device": label,
                   "minutes": (time.time() - t_start) / 60.0, "curriculum": [c.state() for c in env.curriculum],
                   "joints": env.joint_names, "default": env.default.cpu(), "action_scale": env.act_scale, "ctrl_dt": env.ctrl_dt})
        torch.save(st, ckpt)

    def assist():
        lv = [c.level for c in env.curriculum if hasattr(c, "level")]
        return lv[0] if lv else 0.0

    rl_viz.status(ctx, "Learning: %d robots on %s (%d shown)" % (n, label, poser.k))
    try:
        while True:
            elapsed = time.time() - t_start
            if elapsed > minutes * 60:
                break
            msgs = ctx.messages("control") if hasattr(ctx, "messages") else []
            ctl = [m["data"] for m in msgs if isinstance(m, dict) and isinstance(m.get("data"), dict)]
            if any(c.get("watch") for c in ctl):
                watched_until = time.time() + 15.0
            fin = [c for c in ctl if str(c.get("control", "")).lower() in ("finish now", "finish")]
            if fin:
                stop_reason = "asked"
                skip_rest = any(str(c.get("rest", "")).lower() == "skip" for c in fin)
                break
            t0 = time.time()
            for t in range(algo.T):
                act = algo.act(obs["policy"], obs["critic"], t)
                rew, done, info = env.step(act)
                if time.time() < watched_until:
                    poser.live()
                for k_, v_ in info["terms"].items():
                    term_sum[k_] += float(v_.mean())
                term_cnt += 1
                if gait is not None:
                    gait.step(done)
                if tracks:
                    mv = env.cmd[:, :2].norm(dim=-1) > 0.1
                    if bool(mv.any()):
                        track_sum += float(info["terms"][next(r.get("name") or r["term"] for r, _, _ in env.rewards if r["term"] == "track_lin_vel_xy")][mv].mean())
                        track_cnt += 1
                rec.append([round(float(x), 4) for x in env.sim.qpos[0].tolist()])
                o2 = env.observe()
                algo.record(t, rew, done, info["timeout"], o2["critic"])
                if bool(done.any()):
                    idx = done.nonzero(as_tuple=False).flatten()
                    for s_, ts_, r_, c_ in zip(info["success"][idx].tolist(), env.t_success[idx].tolist(), env.ep_ret[idx].tolist(), env.counted[idx].tolist()):
                        if c_:
                            hist.append((1.0 if s_ else 0.0, ts_ if ts_ >= 0 else None, r_))
                    if bool(done[0]):
                        r0 = float(env.ep_ret[0])
                        if len(rec) > 25 and bool(env.counted[0]) and r0 > best_rec_score:
                            best_rec, best_rec_score = rec, r0
                        rec = []
                    env.reset(idx)
                    env.sim.refresh()
                    o2 = env.observe()
                obs = o2
            if track_cnt:
                track_win.append(track_sum / track_cnt)
                track_sum, track_cnt = 0.0, 0
            stats = algo.update(obs["critic"])
            it += 1
            steps_done += algo.T * n
            sps = algo.T * n / max(1e-6, time.time() - t0)
            for c in env.curriculum:
                if c.update(it, rate(), len(hist)):
                    hist.clear()
                    best_rec_score = -1e9
                    msg = "The policy succeeds in most attempts: the help goes down to %.0f%% of the robot's weight." % (100 * assist()) if assist() > 0 else "From now on the robot gets no help at all."
                    ctx.log(msg)
                    rl_viz.status(ctx, msg)
            sc = score()
            if sc > best and len(hist) >= 100 and it > 20:
                best = sc
                save("best so far")
            if time.time() - last_tel > row_every or it == 1:
                last_tel = time.time()
                ts = [h[1] for h in hist if h[0] and h[1] is not None]
                terms = {k_: round(v_ / max(1, term_cnt), 4) for k_, v_ in term_sum.items()}
                row = {"iteration": it, "minutes": round(elapsed / 60, 2), "steps_m": round(steps_done / 1e6, 2), "score": round(sc, 1),
                       "success_pct": round(100.0 * rate(), 1), "time_to_success": round(sum(ts) / len(ts), 2) if ts else None,
                       "return": round(sum(h[2] for h in hist) / max(1, len(hist)), 3), "steps_per_s": round(sps), "assist_pct": round(100 * assist(), 1),
                       "std": round(stats["std"], 3), "kl": round(stats["kl"], 4), "lr": float("%.4g" % stats["lr"]), "terms": terms}
                row["of_minutes"] = round(minutes, 2)
                if gait is not None or tracks:
                    row["gait"] = dict(gait.take() if gait is not None else {}, **({"speed_pct": round(100.0 * sum(track_win) / len(track_win), 1)} if tracks and track_win else {}))
                if env.terrain is not None:
                    row["terrain_row"] = round(float(env.terrain.row.float().mean()), 2)
                if env.drive is not None:
                    row["motors"] = env.motor_report(motor_groups)
                    last_motors = row["motors"] or last_motors
                ctx.telemetry(ch, row)
                gq = row.get("gait") or {}
                curve.write(",".join("" if x is None else str(x) for x in [row["minutes"], it, steps_done, row["score"], row["success_pct"], row["time_to_success"],
                                                      row["return"], row["steps_per_s"], row["assist_pct"], row["std"], row["kl"], row["lr"],
                                                      gq.get("speed_pct"), gq.get("steps_per_s"), gq.get("alternate_pct"), gq.get("slip_cm_s"), gq.get("lift_cm"), gq.get("step_s"),
                                                      None if gq.get("walks") is None else int(bool(gq.get("walks"))), row.get("terrain_row")] + [terms[t] for t in term_names]) + "\n")
                curve.flush()
                term_sum = {t: 0.0 for t in term_names}
                term_cnt = 0
                ctx.progress(min(99, 100 * elapsed / (minutes * 60)), "score %.0f%% · success %.0f%%%s" % (sc, row["success_pct"], " · help %.0f%%" % row["assist_pct"] if env.curriculum else ""))
    finally:
        curve.close()
    if best < 0 or score() >= best:
        save("final")
    rl_viz.status(ctx, "Done: score %.0f%%" % max(0.0, best, score()))
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    final = max(0.0, best, score())
    run_info = {"task_digest": digest, "device": label, "robots": n, "steps_m": round(steps_done / 1e6, 1), "minutes": round((time.time() - t_start) / 60, 1),
                "iterations": it, "algorithm": "PPO", "seed": seed, "stopped": stop_reason}
    scores = {"score": round(float(st.get("score") or final), 1), "success_pct": round(float(st.get("success_pct") or 0.0), 1),
              "help_pct": round(100 * assist(), 1), "measured_on": "training attempts (see Evaluate for held-out conditions)"}
    if last_motors:
        scores["motors"] = dict(last_motors, measured_on="the last seconds of training")
    if gait is not None and gait.last:
        scores["gait"] = dict(gait.last, measured_on="the last seconds of training")
    # the policy files: the best checkpoint, its ONNX network, its card
    import shutil
    shutil.copyfile(ckpt, ctx.output("policy", "policy.pt"))
    algo.load(st)
    try:
        rl_policy.export_onnx(torch, algo, ctx.output("policy", "policy.onnx"), od)
        onnx_note = "policy.onnx written"
    except Exception as e:      # noqa: BLE001
        onnx_note = "ONNX export skipped (%s)" % e
        ctx.log("The ONNX network could not be written here: %s. policy.pt has the policy." % e)
    c = rl_policy.card(task, env, scores, run_info)
    rl_policy.save_json(ctx.output("policy", "card.json"), c)
    # the same under the task's own name: files of several scenarios wired together keep apart (inputs come flat)
    tn = str(task.get("name") or "task")
    shutil.copyfile(ctx.output("policy", "policy.pt"), ctx.output("policy", tn + ".policy.pt"))
    rl_policy.save_json(ctx.output("policy", tn + ".card.json"), c)
    with open(ctx.output("policy", "README.md"), "w", encoding="utf-8") as f:
        f.write(rl_policy.card_markdown(c))
    if best_rec:
        rl_policy.save_json(ctx.output("replay", "replay.json"), {"format": "esasim.robot-replay/1", "robot": task["robot"]["file"], "fps": round(1.0 / env.ctrl_dt),
                                                                "qpos": best_rec[::2], "every_s": 2 * env.ctrl_dt, "return": round(best_rec_score, 3)})
    ctx.log("Policy written (score %.0f%%, success %.0f%% of the attempts counted; %s). Done (%s): %d iterations, %.0f million steps in %.1f minutes." % (
        scores["score"], scores["success_pct"], onnx_note, {"time": "time is up", "asked": "finished on request"}[stop_reason], it, steps_done / 1e6, (time.time() - t_start) / 60))
    return {"score": scores["score"], "success_pct": scores["success_pct"], "help_pct": scores["help_pct"], "steps_m": run_info["steps_m"], "device": label,
            "stopped": stop_reason, "skip_rest": skip_rest}
