"""Robot Lab · the directions test: does a policy go where it is told, and stand still when told to stand?

    report = run(ctx, task, files, policy_path, opts)

Robots (16 by default) are driven together through a fixed script, each command held 6 s (2 s to settle, 4 s measured):
stand still, then forward, back, left, right, turn left, turn right and forward while turning, each followed by a stop. For each the
test measures what the robots do against what they were asked, in their own frame, and whether they fell. It passes a
command when the robots follow it to at least 60% (moving the right way), or, asked to stand, when they drift less than
0.1 m/s with both feet down at least 80% of the time. A policy passes when it passes every command.

On a terrain the robots start on its middle row, spread over its kinds of ground, so the test is on the scenario's own
ground. The report goes to policies/<scenario>/directions.json and the log; the training keeps it with the policy. For
each fall it says where: the robot's place, how long into the command, and the scene item it was nearest (within 2 m).
"""
import json
import math

import rl_policy
import rl_ppo
import rl_train

_MOVES = [("forward", (0.8, 0.0, 0.0)), ("back", (-0.4, 0.0, 0.0)), ("left", (0.0, 0.25, 0.0)), ("right", (0.0, -0.25, 0.0)),
          ("turn left", (0.0, 0.0, 0.8)), ("turn right", (0.0, 0.0, -0.8)), ("forward, turning", (0.6, 0.0, 0.5))]
# each move, then a stop: does it stop and stand with its feet down (and not fall) after each kind of move?
SCRIPT = [("stand still", (0.0, 0.0, 0.0))] + [x for name, c in _MOVES for x in ((name, c), ("stop after " + name, (0.0, 0.0, 0.0)))]
SETTLE_S, MEASURE_S = 2.0, 4.0


def os_base(model):
    """a scene item's short name: kerb-15-cm_413536033.prop.json -> kerb-15-cm"""
    b = str(model).rsplit("/", 1)[-1].split(".")[0]
    return b.rsplit("_", 1)[0] if "_" in b and b.rsplit("_", 1)[1].isdigit() else b


def _where(env, i, items, t):
    """where robot i fell: its place, its pelvis height, the scene item nearest to it (centre to centre)"""
    pos = env.base_pos()[i].tolist()
    w = {"x": round(pos[0], 2), "y": round(pos[1], 2), "z": round(pos[2], 2), "after_s": round(t, 2), "near": "open floor"}
    if items:
        d, nm = min((((pos[0] - x) ** 2 + (pos[1] - y) ** 2) ** 0.5, nm) for nm, x, y in items)
        w["near_m"] = round(d, 2)
        if d < 2.0:
            w["near"] = nm
    return w


def run(ctx, task, files, policy_path, opts=None, log=None):
    import torch
    o = opts or {}
    log = log or ctx.log
    st = torch.load(policy_path, map_location="cpu", weights_only=False)
    if st.get("format") != rl_policy.FORMAT:
        raise ValueError("%s is not a Robot Lab policy." % policy_path)
    task = dict(task)
    task["terminations"] = [t for t in (task.get("terminations") or []) if t.get("term") != "time_out"] + [{"term": "time_out", "seconds": 1e9}]
    task["commands"] = {}
    task["curriculum_terms"] = []
    ev = dict(task.get("events") or {})
    ev["interval"] = []
    ev["reset"] = [e for e in ev.get("reset", []) if e.get("term") not in ("random_xy",)]
    task["events"] = ev
    n = int(o.get("robots") or 16)
    env, label, mjm = rl_train.setup(task, files, n, o.get("backend") or "cpu", train=False, seed=int(o.get("seed") or 11), log=None)
    if env.obs_dims["policy"] != int(st["obs_dim"]) or env.na != int(st["act_dim"]):
        raise ValueError("The policy reads %d inputs and drives %d joints; %s gives %d and has %d." % (st["obs_dim"], st["act_dim"], task.get("name"), env.obs_dims["policy"], env.na))
    algo = rl_ppo.PPO(torch, env.dev, n, int(st["obs_dim"]), int(st["priv_dim"]), int(st["act_dim"]), horizon=1,
                      hidden=tuple(int(x.shape[0]) for k, x in st["ac"].items() if k.startswith("actor.") and k.endswith(".weight"))[:-1])
    algo.load(st)
    T = env.terrain
    if T is not None:
        rows, kinds = T.L["rows"], len(list(T.kinds))
        for i in range(n):
            T.row[i], T.col[i] = rows // 2, i % kinds
    env.startup()
    env.reset_all()
    obs = env.observe()
    dt = env.ctrl_dt
    # feet down: as idle_feet_down counts them (on anything) when the task has it, else as feet_slide does (on the floor)
    feet = next((fp_ for r_, fn_, fp_ in env.rewards if r_.get("term") == "idle_feet_down"), None) or \
        next((fp_ for r_, fn_, fp_ in env.rewards if r_.get("term") == "feet_slide"), None)
    steps_settle, steps_all = int(round(SETTLE_S / dt)), int(round((SETTLE_S + MEASURE_S) / dt))
    items = [(os_base(it.get("model") or it.get("kind") or "item"), float(it["position"][0]), float(it["position"][1]))
             for it in ((task.get("scene") or {}).get("items") or []) if it.get("position")]
    out = []
    for name, c in SCRIPT:
        acc = torch.zeros(n, 3, device=env.dev)
        down, k, falls, where = 0.0, 0, 0, []
        for s in range(steps_all):
            env.cmd[:, 0], env.cmd[:, 1], env.cmd[:, 2] = c[0], c[1], c[2]
            a = algo.act(obs["policy"], obs["critic"], deterministic=True)
            rew, done, info = env.step(a)
            env.cmd[:, 0], env.cmd[:, 1], env.cmd[:, 2] = c[0], c[1], c[2]
            failed = info["failed"].bool()
            if bool(failed.any()):
                falls += int(failed.sum())
                ids = torch.nonzero(failed).flatten()
                for i in ids.tolist():          # where each one fell: what it was standing near, and how long into the command
                    where.append(_where(env, i, items, s * dt))
                env.reset(ids)
            if s >= steps_settle:
                v, w = env.base_lin_vel_local(), env.base_ang_vel_local()
                acc += torch.stack([v[:, 0], v[:, 1], w[:, 2]], -1)
                if feet is not None:
                    down += float(env.body_contacts(feet["bodies"], feet.get("against") or "any").all(-1).float().mean())
                k += 1
            obs = env.observe()
        does = (acc / max(1, k)).mean(0).tolist()
        row = {"command": name, "asked": list(c), "does": [round(x, 3) for x in does], "falls": falls}
        lin, ang = math.hypot(c[0], c[1]), abs(c[2])
        if lin + ang < 1e-6:
            drift = math.hypot(does[0], does[1])
            row["drift_m_s"] = round(drift, 3)
            row["feet_down_pct"] = round(100.0 * down / max(1, k), 1) if feet is not None else None
            row["ok"] = drift < 0.1 and (row["feet_down_pct"] is None or row["feet_down_pct"] >= 80) and falls == 0
            row["words"] = "drifts %.2f m/s, both feet down %s of the time" % (drift, "%.0f%%" % row["feet_down_pct"] if row["feet_down_pct"] is not None else "?")
        else:
            parts = []
            if lin > 0:
                err = math.hypot(does[0] - c[0], does[1] - c[1])
                parts.append((max(0.0, 1.0 - err / lin), lin))
            if ang > 0:
                parts.append((max(0.0, 1.0 - abs(does[2] - c[2]) / ang), ang))
            follow = sum(f * w for f, w in parts) / sum(w for f, w in parts)
            row["follow_pct"] = round(100.0 * follow, 1)
            row["ok"] = follow >= 0.6 and falls <= n // 4
            row["words"] = "asked %+.2f, %+.2f m/s, %+.2f rad/s; does %+.2f, %+.2f m/s, %+.2f rad/s: follows %.0f%%" % (c[0], c[1], c[2], does[0], does[1], does[2], 100 * follow)
        if falls:
            row["words"] += "; %d fall%s" % (falls, "" if falls == 1 else "s")
            row["fell"] = where
            near = {}
            for w in where:
                near[w["near"]] = near.get(w["near"], 0) + 1
            row["words"] += " (" + ", ".join("%s %d" % (k_, v_) for k_, v_ in sorted(near.items(), key=lambda kv: -kv[1])) + ")"
        out.append(row)
        log("Directions · %-26s %s %s" % (name, "pass" if row["ok"] else "FAIL", row["words"]))
    passed = all(r["ok"] for r in out)
    report = {"format": "esasim.robot-directions/1", "task": task.get("name"), "policy": st.get("task"), "robots": n, "device": label,
              "settle_s": SETTLE_S, "measure_s": MEASURE_S, "passed": passed, "failed": [r["command"] for r in out if not r["ok"]], "commands": out}
    log("Directions test of %s on %s: %s." % (st.get("task"), task.get("name"), "passed, every command followed" if passed else "FAILED: " + ", ".join(report["failed"])))
    return report
