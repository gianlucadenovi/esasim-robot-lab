"""Robot Lab · driving a robot by hand: one robot, its policy, real time, commands from the dashboard.

    summary = drive(ctx, task, files, policy_path, opts)

The dashboard sends, on channel "drive", {"x": forward, "y": to the left, "turn": to the left} (each -1 to 1) and the top
speed; "push" shoves the robot; "save" keeps the drive so far as a test; "end" ends the session. The robot follows the
commands as on the real machine: its policy reads them as its velocity command. Without a command for three seconds (the page
closed), it stands still.

Messages reach the worker in bunches (about one a second), so they are played as a timeline, not read as a state: a key
tapped and let go within one bunch moves the robot for a short step instead of being undone by its own release, and a key
held down (said again and again) is one command. A gamepad's sticks ("stick": true) are a state instead: only the newest
position of a bunch counts, so a stick moved smoothly does not queue up steps. Each command carries the page's clock ("at",
ms); the robot sends back the one it is doing, so the page can show how far behind it is.

What it sends, on channel "drive", a few times a second:
    frames   the robot's poses since the last message (base position, orientation, joint angles), to play smoothly
    ground   the heights around the robot (when it has moved far enough), to draw the ground it walks on
    props    (with "ready") the scene's objects: their GLB, where they stand, their boxes; prop_poses: the movable ones that moved
    live     how it does: what was asked and what it does, its lean, falls and pushes, power and the busiest motors
    event    "fell", "getting_up" and "up" when it falls and gets back on its feet

When it falls and the robot has a getting-up policy (opts getup_policy: a scenario's policy that learnt to get up from
the floor, reading the same inputs), that policy takes over until the robot stands again (0.5 s upright), then the walking
policy takes back; without one, or if it is not up within 12 s, the robot is put back on its feet where it fell.
The whole drive (every command and push, with its time) is kept, so it can be played again as a test.
"""
import json
import math
import time

import rl_policy
import rl_ppo
import rl_train

DRIVE_FORMAT = "esasim.robot-drive/1"


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def drive(ctx, task, files, policy_path, opts=None):
    import torch
    o = opts or {}
    st = torch.load(policy_path, map_location="cpu", weights_only=False)
    if st.get("format") != rl_policy.FORMAT:
        raise ValueError("%s is not a Robot Lab policy." % policy_path)
    # one robot, as in evaluation (no exploration, no training noise), attempts that do not time out
    task = dict(task)
    task["terminations"] = [t for t in (task.get("terminations") or []) if t.get("term") != "time_out"] + [{"term": "time_out", "seconds": 1e9}]
    task["commands"] = {}
    task["curriculum_terms"] = []
    ev = dict(task.get("events") or {})
    ev["interval"] = []
    ev["reset"] = [e for e in ev.get("reset", []) if e.get("term") not in ("random_yaw", "random_xy")]
    task["events"] = ev
    gp_path = o.get("getup_policy")
    if gp_path:      # (the falls are the drive's to handle: a fall ends nothing, the getting-up policy takes over)
        task["terminations"] = [t for t in task["terminations"] if t.get("term") != "condition"]
    env, label, mjm = rl_train.setup(task, files, 1, o.get("backend") or "cpu", train=False, seed=int(o.get("seed") or 7), log=ctx.log)
    if env.obs_dims["policy"] != int(st["obs_dim"]) or env.na != int(st["act_dim"]):
        raise ValueError("The %s policy reads %d inputs and drives %d joints; %s gives %d and has %d: train it for this robot first." % (
            st.get("task"), st["obs_dim"], st["act_dim"], task.get("name"), env.obs_dims["policy"], env.na))
    algo = rl_ppo.PPO(torch, env.dev, 1, int(st["obs_dim"]), int(st["priv_dim"]), int(st["act_dim"]), horizon=1,
                      hidden=tuple(int(x.shape[0]) for k, x in st["ac"].items() if k.startswith("actor.") and k.endswith(".weight"))[:-1])
    algo.load(st)
    getup = None
    if gp_path:
        sg = torch.load(gp_path, map_location="cpu", weights_only=False)
        if sg.get("format") == rl_policy.FORMAT and int(sg["obs_dim"]) == int(st["obs_dim"]) and int(sg["act_dim"]) == int(st["act_dim"]):
            getup = rl_ppo.PPO(torch, env.dev, 1, int(sg["obs_dim"]), int(sg["priv_dim"]), int(sg["act_dim"]), horizon=1,
                               hidden=tuple(int(x.shape[0]) for k, x in sg["ac"].items() if k.startswith("actor.") and k.endswith(".weight"))[:-1])
            getup.load(sg)
            ctx.log("When it falls, the %s policy gets it up." % sg.get("task"))
        else:
            ctx.log("The getting-up policy %s does not read what %s reads: falls put the robot back on its feet instead." % (sg.get("task"), st.get("task")))
    mode, mode_t, up_t = "walk", 0.0, 0.0      # (walk, or getup: since when, and how long it has stood)
    try:          # (fallen: the base lower than the task's fall height above the ground)
        fall_h = float(((task.get("conditions") or {}).get("pelvis_low") or {}).get("params", {}).get("min_height") or 0.45)
    except (TypeError, ValueError):
        fall_h = 0.45
    import rl_viz
    _, qadr = rl_viz.robot_file(mjm)
    # where it starts: a kind of ground and a difficulty on a terrain, the middle of the floor otherwise
    T = env.terrain
    if T is not None:
        kinds = list(T.kinds)
        want = str(o.get("ground") or "").strip()
        col = next((i for i, k in enumerate(kinds) if k == want), 0)
        rows = T.L["rows"]
        row = {"easy": 0, "medium": rows // 2, "hard": rows - 1}.get(str(o.get("difficulty") or "medium").lower(), rows // 2)
        T.col[0], T.row[0] = col, row
    env.startup()
    env.reset_all()
    obs = env.observe()
    # the scene's objects (its .prop.json items): what they look like (their GLB) and where they stand, for the page to
    # draw; the movable ones are followed as they move
    import rl_model
    props, moving = [], []
    items = [it for it in ((task.get("scene") or {}).get("items") or []) if isinstance(it, dict) and it.get("kind") == "prop"]
    for i, it in enumerate(items):
        model = str(it.get("model") or "")
        if not model.lower().endswith(".prop.json"):
            continue
        try:
            with open(rl_model.find_file(files, model), encoding="utf-8") as fh:
                pj = json.load(fh)
            bid = env.body_id("prop_%d" % i)
            p_ = [float(x) for x in env.sim.xpos[0, bid].tolist()]
            q_ = [float(x) for x in env.sim.xquat[0, bid].tolist()]
        except Exception as e:      # noqa: BLE001
            ctx.log("The object %s is not drawn in the Test view: %s" % (model, e))
            continue
        props.append({"id": i, "model": pj.get("model"), "title": pj.get("title") or pj.get("name"),
                      "pos": [round(x, 4) for x in p_], "quat": [round(q_[1], 5), round(q_[2], 5), round(q_[3], 5), round(q_[0], 5)],
                      "boxes": [list(g["pos"]) + list(g["half_size"]) for g in pj.get("geoms", []) if g.get("type") == "box" and g.get("half_size")]})
        if (pj.get("physics") or {}).get("movable") and not it.get("fixed", False):
            moving.append((i, bid))
    moved = {}
    if props:
        ctx.log("The Test view draws the %d objects of %s." % (len(props), task.get("name")))
    pace_at, pace_sim, pace_slow = 0.0, 0.0, 0.0
    top = float(o.get("speed") or 0.8)
    minutes = float(o.get("minutes") or 15)
    dt = env.ctrl_dt
    cmd = [0.0, 0.0, 0.0]
    cmd_at = None
    last_cmd_at = 0.0
    TAP = 0.4                    # a tap: this long a step
    queue = []                   # commands to play: [cmd, seconds (None: until the next), page time]
    seg_left = None
    rec = {"format": DRIVE_FORMAT, "robot": task["robot"]["file"], "place": task.get("name"), "policy": st.get("task"),
           "ground": o.get("ground"), "difficulty": o.get("difficulty"), "commands": [], "pushes": [], "falls": []}
    # what it does: asked against done, lean, falls, effort
    M = {"moving_s": 0.0, "err": 0.0, "asked": 0.0, "max_tilt": 0.0, "falls": 0, "pushes": 0, "dist": 0.0, "energy": 0.0, "t": 0.0,
         "steps": 0, "slip": 0.0, "contact": 0.0, "alt": 0, "same": 0}
    # the feet: does it step, or slide along the ground? (the feet of the task's feet_slide term)
    import rl_terms
    feet = next((fp_ for r_, fn_, fp_ in env.rewards if r_.get("term") == "feet_slide"), None)
    last_fp, last_c, foot_air, last_foot = None, None, None, -1
    rec["poses"] = []            # the robot ten times a second: [t, x, y, z, qx, qy, qz, qw, joints...]
    pose_at = -1.0
    frames, last_send, ground_at = [], 0.0, None
    try:          # Windows: sleeps to the millisecond while driving (else to about 16 ms)
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:      # noqa: BLE001
        pass
    t0 = time.time()
    sim_t = 0.0
    ctx.log("Driving %s with the %s policy on %s (%s): send commands from the dashboard's Test tab." % (
        st.get("task"), st.get("task"), task.get("name"), label))
    ctx.telemetry("drive", {"ready": True, "place": task.get("name"), "policy": st.get("task"), "device": label,
                            "ground": o.get("ground"), "difficulty": o.get("difficulty"), "top_speed": top, "props": props})
    ended = "time"
    while True:
        now = time.time() - t0
        if now > minutes * 60:
            break
        # commands from the page
        stop = False
        batch = []
        for m in ctx.messages("drive") if hasattr(ctx, "messages") else []:
            d = m.get("data") if isinstance(m, dict) else None
            if not isinstance(d, dict):
                continue
            if d.get("end"):
                stop = True
            if d.get("speed") is not None:
                top = max(0.1, min(2.0, float(d["speed"])))
            if any(k in d for k in ("x", "y", "turn")):
                c = [max(-1.0, min(1.0, float(d.get("x") or 0))), max(-1.0, min(1.0, float(d.get("y") or 0))), max(-1.0, min(1.0, float(d.get("turn") or 0)))]
                batch.append((c, d.get("at"), bool(d.get("stick"))))
                last_cmd_at = now
            if d.get("push"):
                s = max(0.1, min(3.0, float(d.get("strength") or 0.8)))
                yaw = _yaw(env.base_quat()[0].tolist())
                side = 1.0 if (M["pushes"] % 2 == 0) else -1.0          # from the left, then the right
                dv = torch.tensor([[-math.sin(yaw) * s * side, math.cos(yaw) * s * side]], device=env.dev)
                env.sim.kick(dv)
                M["pushes"] += 1
                rec["pushes"].append([round(sim_t, 3), round(s, 2), side])
            if d.get("save"):
                name = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in str(d.get("name") or "drive"))[:40].strip("-") or "drive"
                path = ctx.output("out", "tests/drives/%s.drive.json" % name)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(dict(rec, name=name, seconds=round(sim_t, 2)), f, indent=1)
                ctx.telemetry("drive", {"saved": name})
                ctx.log("Saved the drive so far as tests/drives/%s.drive.json (kept when the session ends)." % name)
        if stop:
            ended = "asked"
            break
        # the bunch as a timeline: a press let go before the bunch ends is a short step; the same command said again is one;
        # a stick is where it is now (its positions on the way there are not steps)
        for i, (c, at, stick) in enumerate(batch):
            last = i == len(batch) - 1
            if last:
                queue.append([c, None, at])
            elif any(c) and batch[i + 1][0] != c and not stick and not batch[i + 1][2]:
                queue.append([c, TAP, at])
        if len(queue) > 8:
            queue = [q_ for q_ in queue[:-1] if q_[1] is not None][-6:] + queue[-1:]      # too far behind: drop old taps
        while queue and (seg_left is None or seg_left <= 0):
            nxt = queue[0]
            if nxt[1] is None and len(queue) > 1:
                queue.pop(0)
                continue
            if nxt[0] != cmd or nxt[2] != cmd_at:
                rec["commands"].append([round(sim_t, 3), nxt[0][0], nxt[0][1], nxt[0][2], round(top, 2)])
            cmd, cmd_at = list(nxt[0]), nxt[2]
            if nxt[1] is None:
                seg_left = None
                break
            seg_left = nxt[1]
            queue.pop(0)
        if now - last_cmd_at > 3.0 and any(cmd) and seg_left is None:
            cmd = [0.0, 0.0, 0.0]          # the page stopped saying it: stand still
            queue = []
            rec["commands"].append([round(sim_t, 3), 0.0, 0.0, 0.0, round(top, 2)])
        # one control step at real speed (getting up: asked to stand, the getting-up policy acting)
        if mode == "getup":
            env.cmd[0, 0] = env.cmd[0, 1] = env.cmd[0, 2] = 0.0
            obs = env.observe()
        else:
            env.cmd[0, 0] = cmd[0] * top
            env.cmd[0, 1] = cmd[1] * top * 0.5
            env.cmd[0, 2] = cmd[2] * 1.0
        step_start = time.time()
        a = (getup if mode == "getup" else algo).act(obs["policy"], obs["critic"], deterministic=True)
        rew, done, info = env.step(a)
        sim_t += dt
        if seg_left is not None:
            seg_left -= dt
            if seg_left <= 0 and not queue:
                cmd, seg_left = [0.0, 0.0, 0.0], None          # the tap is over and nothing came after it
        # how it does
        q = env.base_quat()[0].tolist()
        z = env.base_zaxis()[0].tolist()
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, z[2]))))
        M["max_tilt"] = max(M["max_tilt"], tilt)
        v = env.base_lin_vel_local()[0].tolist()
        w = env.base_ang_vel_local()[0].tolist()
        asked = [float(env.cmd[0, 0]), float(env.cmd[0, 1]), float(env.cmd[0, 2])]
        if abs(asked[0]) + abs(asked[1]) > 0.05:
            M["moving_s"] += dt
            M["err"] += math.hypot(v[0] - asked[0], v[1] - asked[1]) * dt
            M["asked"] += math.hypot(asked[0], asked[1]) * dt
        M["dist"] += math.hypot(v[0], v[1]) * dt
        if feet is not None:
            fst = rl_terms._feet_state(env, feet)
            fpos = torch.stack([env.body_pos(b)[0, :2] for b in feet["bodies"]])
            c = fst["c"][0]
            if foot_air is None:
                foot_air = [0.0] * len(feet["bodies"])
            moving_now = abs(asked[0]) + abs(asked[1]) + abs(asked[2]) > 0.05
            if last_fp is not None and moving_now:
                fv = (fpos - last_fp).norm(dim=-1) / dt
                both = c & last_c
                M["slip"] += float((fv * both.float()).sum()) * dt
                M["contact"] += float(both.float().sum()) * dt
            for j, cj in enumerate(c.tolist()):
                if cj and foot_air[j] > 0.05 and moving_now:          # a step: a foot lands after a real swing (not chatter)
                    M["steps"] += 1
                    if len(foot_air) == 2 and last_foot >= 0:
                        M["alt" if last_foot != j else "same"] += 1
                    last_foot = j
                foot_air[j] = 0.0 if cj else foot_air[j] + dt
            last_fp, last_c = fpos.clone(), c.clone()
        if env.drive is not None:
            tau, jv = env.sim.tq.float()[0, :env.na], env.jv()[0]
            M["energy"] += float((tau * jv).clamp(min=0).sum()) * dt
        M["t"] += dt
        frames.append([round(sim_t, 3)] + [round(x, 4) for x in env.base_pos()[0].tolist()] + [round(x, 5) for x in (q[1], q[2], q[3], q[0])] +
                      [round(float(env.sim.qpos[0, a_[0]]) - a_[1], 4) if a_ else 0.0 for a_ in qadr])
        if sim_t - pose_at >= 0.1:
            pose_at = sim_t
            rec["poses"].append(frames[-1])
            # the same pose for the 3D scene views (channel robots), ten times a second
            fr = frames[-1]
            ctx.telemetry("robots", {"list": [{"id": 0, "pos": fr[1:4], "quat": fr[4:8], "q": fr[8:]}]})
        # fallen? (low above the ground under it, or leaning past 60°): the getting-up policy takes over
        if getup is not None:
            pz = env.base_pos()[0].tolist()
            hg = pz[2] - float(env.ground_under(torch.tensor([pz[0]], device=env.dev), torch.tensor([pz[1]], device=env.dev))[0]) if env.terrain is not None else pz[2]
            down_now = hg < fall_h or z[2] < 0.5
            if mode == "walk" and down_now:
                mode, mode_t, up_t = "getup", sim_t, 0.0
                M["falls"] += 1
                rec["falls"].append([round(sim_t, 3), round(pz[0], 2), round(pz[1], 2)])
                ctx.telemetry("drive", {"event": "getting_up", "t": round(sim_t, 2)})
            elif mode == "getup":
                up_t = up_t + dt if (hg > fall_h + 0.15 and z[2] > 0.85) else 0.0
                if up_t >= 0.5:
                    mode = "walk"
                    rec.setdefault("getups", []).append([round(mode_t, 3), round(sim_t - mode_t, 2)])
                    ctx.telemetry("drive", {"event": "up", "t": round(sim_t, 2), "took_s": round(sim_t - mode_t, 1)})
                elif sim_t - mode_t > 12.0:
                    mode = "walk"
                    info["failed"][0] = True        # (not up in 12 s: put back on its feet, as without the policy)
                    M["falls"] -= 1
        if bool(info["failed"][0]):
            M["falls"] += 1
            p = env.base_pos()[0].tolist()
            rec["falls"].append([round(sim_t, 3), round(p[0], 2), round(p[1], 2)])
            ctx.telemetry("drive", {"event": "fell", "t": round(sim_t, 2)})
            # back on its feet where it fell, facing the same way
            env.reset(torch.tensor([0], device=env.dev))
            qq = env.sim.qpos[0:1].clone().float()
            qq[0, 0], qq[0, 1] = p[0], p[1]
            if env.terrain is not None:
                qq[0, 2] = float(env.q0[2]) + float(env.ground_under(torch.tensor([p[0]], device=env.dev), torch.tensor([p[1]], device=env.dev))[0])
            yaw = _yaw(q)
            qq[0, 3:7] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            env.sim.set_rows(torch.tensor([0], device=env.dev), qq, torch.zeros(1, mjm.nv, device=env.dev), torch.zeros(1, mjm.nu, device=env.dev))
            if env.drive is not None:
                env.drive.reset_rows(torch.tensor([0], device=env.dev), qq[:, env.jq_adr])
            env.sim.refresh()
        obs = env.observe()
        # to the page, five times a second
        if now - last_send >= 0.2:
            last_send = now
            p = env.base_pos()[0].tolist()
            item = {"frames": frames, "live": _live(env, M, asked, v, w, tilt, top)}
            item["live"]["cmd"] = [round(x, 2) for x in cmd]
            item["live"]["cmd_at"] = cmd_at
            frames = []
            # the movable objects that moved (pushed, knocked over)
            pp = []
            for i, bid in moving:
                pos_ = [round(float(x), 4) for x in env.sim.xpos[0, bid].tolist()]
                qw_ = [round(float(x), 5) for x in env.sim.xquat[0, bid].tolist()]
                row = [i] + pos_ + [qw_[1], qw_[2], qw_[3], qw_[0]]
                if moved.get(i) != row:
                    moved[i] = row
                    pp.append(row)
            if pp:
                item["prop_poses"] = pp
            if env.terrain is not None and (ground_at is None or math.hypot(p[0] - ground_at[0], p[1] - ground_at[1]) > 2.5):
                ground_at = p
                item["ground"] = _ground(env, p)
            ctx.telemetry("drive", item)
        # real speed, against the clock: a sleep that oversleeps (Windows wakes in steps of about 16 ms) is made up by the
        # next steps instead of adding up; far behind (the worker paused), it carries on from now rather than rushing
        spent = time.time() - step_start
        ahead = (t0 + sim_t) - time.time()
        if ahead > 0.001:
            time.sleep(ahead)
        elif ahead < -0.25:
            t0 += -ahead - 0.25
            pace_slow += -ahead - 0.25
        # how well it keeps up, every half minute in the log
        if now - pace_at >= 30.0:
            if pace_at > 0:
                ctx.log("Simulation at %.0f%% of real time over the last %.0f s (a step takes %.1f ms of the %.1f ms it has)." % (
                    100.0 * (sim_t - pace_sim) / max(1e-6, now - pace_at), now - pace_at, 1000.0 * spent, 1000.0 * dt))
            pace_at, pace_sim = now, sim_t
    try:
        import ctypes
        ctypes.windll.winmm.timeEndPeriod(1)
    except Exception:      # noqa: BLE001
        pass
    rec["seconds"] = round(sim_t, 2)
    summary = _summary(M)
    rec["summary"] = summary
    with open(ctx.output("out", "tests/drives/last.drive.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    ctx.telemetry("drive", {"ended": ended, "summary": summary})
    ctx.log("Drive ended (%s): %s" % ("you ended it" if ended == "asked" else "time is up", summary["words"]))
    return summary


def _live(env, M, asked, v, w, tilt, top):
    out = {"asked": [round(asked[0], 2), round(asked[1], 2), round(asked[2], 2)], "does": [round(v[0], 2), round(v[1], 2), round(w[2], 2)],
           "tilt": round(tilt, 1), "top_speed": round(top, 2)}
    out.update(_summary(M, words=False))
    rep = env.motor_report(_groups(env)) if env.drive is not None else None
    if rep:
        g = max(rep["groups"].items(), key=lambda kv: kv[1]["peak_torque_pct"])
        out["power_w"] = rep["power_w"]
        out["busiest"] = {"group": g[0], "pct": g[1]["peak_torque_pct"]}
    return out


def _groups(env):
    import rl_actuator
    return rl_actuator.groups_of(env.task)


def _summary(M, words=True):
    follow = max(0.0, 100.0 * (1.0 - M["err"] / M["asked"])) if M["asked"] > 0.05 else None
    moving = M["moving_s"]
    s = {"steps_per_s": round(M["steps"] / moving, 2) if moving > 1.0 else None,
         "slip_cm_s": round(100.0 * M["slip"] / M["contact"], 1) if M["contact"] > 0.5 else None,
         "alternate_pct": round(100.0 * M["alt"] / (M["alt"] + M["same"]), 1) if M["alt"] + M["same"] >= 4 else None,
         "follow_pct": round(follow, 1) if follow is not None else None, "falls": M["falls"], "pushes": M["pushes"], "max_tilt": round(M["max_tilt"], 1),
         "distance_m": round(M["dist"], 1), "seconds": round(M["t"], 1),
         "energy_j_per_m": round(M["energy"] / M["dist"], 1) if M["dist"] > 1.0 and M["energy"] > 0 else None}
    if words:
        parts = []
        parts.append("it followed your commands %s" % ("to %.0f%%" % follow if follow is not None else "(you did not ask it to move)"))
        parts.append("it fell %d time%s" % (M["falls"], "" if M["falls"] == 1 else "s") if M["falls"] else "it never fell")
        if s["steps_per_s"] is not None:
            parts.append("took %.1f steps a second%s, its feet sliding %.0f cm/s on the ground" % (
                s["steps_per_s"], " (feet taking turns in %.0f%% of steps)" % s["alternate_pct"] if s["alternate_pct"] is not None else "", s["slip_cm_s"] or 0))
        if M["pushes"]:
            parts.append("took %d push%s" % (M["pushes"], "" if M["pushes"] == 1 else "es"))
        parts.append("walked %.0f m in %.0f s, leaning at most %.0f°" % (M["dist"], M["t"], M["max_tilt"]))
        s["words"] = "; ".join(parts) + "."
    return s


def _ground(env, p, half=4.0, res=0.1):
    """the heights around p: a square of side 2·half, every res metres (for the page to draw)"""
    import torch
    n = int(round(2 * half / res)) + 1
    xs = torch.linspace(p[0] - half, p[0] + half, n, device=env.dev)
    ys = torch.linspace(p[1] - half, p[1] + half, n, device=env.dev)
    X = xs.unsqueeze(0).expand(n, n)
    Y = ys.unsqueeze(1).expand(n, n)
    H = env.ground_under(X, Y)
    return {"x0": round(p[0] - half, 3), "y0": round(p[1] - half, 3), "res": res, "n": n, "cm": [int(round(100 * float(h))) for h in H.flatten().tolist()]}
