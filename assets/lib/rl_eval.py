"""Robot Lab · evaluating a policy: the task's own test, the same on every machine.

The policy acts without exploration noise, the sensors without training noise, on seeds it never trained on, with no
curriculum help (unless asked), until the number of attempts the task's evaluation asks for are done. It reports the
success rate, the time to success, the return, why attempts failed, and each reward term's mean.
"""
import time

import rl_policy
import rl_ppo
import rl_task
import rl_train
import rl_viz


def evaluate(ctx, task, files, policy_path, overrides=None):
    import torch
    ov = overrides or {}
    ev = task.get("evaluation") or {}
    episodes = int(ov.get("episodes") or ev.get("episodes") or 200)
    seed = int(ov.get("seed") or ev.get("seed") or 1000)
    torch.manual_seed(seed)
    st = torch.load(policy_path, map_location="cpu", weights_only=False)
    if st.get("format") != rl_policy.FORMAT:
        raise ValueError("%s is not a Robot Lab policy." % policy_path)
    n = min(episodes, rl_train.environments(task, ov.get("environments")))
    env, label, mjm = rl_train.setup(task, files, n, ov.get("backend") or "auto", train=False, seed=seed, log=ctx.log)
    n = env.n
    if env.obs_dims["policy"] != int(st["obs_dim"]) or env.na != int(st["act_dim"]):
        raise ValueError("The policy reads %d inputs and drives %d joints; this task gives %d and has %d: they do not match." % (
            st["obs_dim"], st["act_dim"], env.obs_dims["policy"], env.na))
    if st.get("task_digest") and st["task_digest"] != rl_task.digest(task):
        ctx.log("Note: the policy was trained on another version of this task (%s, now %s)." % (st["task_digest"], rl_task.digest(task)))
    algo = rl_ppo.PPO(torch, env.dev, n, int(st["obs_dim"]), int(st["priv_dim"]), int(st["act_dim"]), horizon=1,
                      hidden=tuple(int(x.shape[0]) for k, x in st["ac"].items() if k.startswith("actor.") and k.endswith(".weight"))[:-1])
    algo.load(st)
    with_help = bool(ov.get("with_help"))
    for c in env.curriculum:
        c.load(st.get("curriculum", [{}])[0] if with_help else {"level": 0.0})
    show = int(ov.get("show") if ov.get("show") is not None else 4)
    rf, qadr = rl_viz.write_view(ctx, task, mjm, show, terrain=getattr(env, "terrain_src", None))
    poser = rl_viz.Poser(env, qadr, k=show, hz=20, ctx=ctx)
    feet = next((p.get("bodies") for r, _, p in env.rewards if r["term"] in ("feet_air_time", "feet_clearance", "feet_slide", "feet_phase") and p.get("bodies")), None)
    gait = rl_train.Gait(env, feet) if feet else None
    walking = bool(task.get("commands")) and "track_lin_vel_xy" in [r["term"] for r, _, _ in env.rewards]
    env.startup()
    env.reset_all()
    obs = env.observe()
    rl_viz.status(ctx, "Evaluating: %d attempts on held-out conditions%s" % (episodes, ", with the training help" if with_help else ", no help"))
    first = torch.ones(n, dtype=torch.bool, device=env.dev)       # the shown robots' first attempt plays in real time
    done_eps = []          # (success, seconds to success, return, failed, steps)
    term_sum, term_cnt = {}, 0
    t0 = time.time()
    want = episodes
    while len(done_eps) < want:
        a = algo.act(obs["policy"], obs["critic"], deterministic=not ov.get("stochastic"))
        t_step = time.time()
        rew, done, info = env.step(a)
        if poser.k and bool(first[:poser.k].any()):
            poser.live()
            time.sleep(max(0.0, env.ctrl_dt - (time.time() - t_step)))
        for k_, v_ in info["terms"].items():
            term_sum[k_] = term_sum.get(k_, 0.0) + float(v_.mean())
        term_cnt += 1
        if gait is not None:
            gait.step(done)
        if bool(done.any()):
            idx = done.nonzero(as_tuple=False).flatten()
            where = [(env.terrain.kinds[int(env.terrain.col[i])], int(env.terrain.row[i])) for i in idx.tolist()] if env.terrain is not None else [None] * idx.numel()
            for (i, s_, ts_, r_, f_, c_, k_), w_ in zip(zip(idx.tolist(), info["success"][idx].tolist(), env.t_success[idx].tolist(), env.ep_ret[idx].tolist(),
                                                            info["failed"][idx].tolist(), env.counted[idx].tolist(), env.steps[idx].tolist()), where):
                if c_ and len(done_eps) < want:
                    done_eps.append((bool(s_), ts_ if ts_ >= 0 else None, r_, bool(f_), int(k_), w_))
            first[idx] = False
            env.reset(idx)
            env.sim.refresh()
        obs = env.observe()
        ctx.progress(min(99, 100 * len(done_eps) / want), "%d of %d attempts" % (len(done_eps), want))
    N = len(done_eps)
    succ = [e for e in done_eps if e[0]]
    fails = [e for e in done_eps if e[3]]
    ts = [e[1] for e in succ if e[1] is not None]
    scores = {
        "success_pct": round(100.0 * len(succ) / max(1, N), 1),
        "score": round(100.0 * len(succ) / max(1, N), 1),
        "episodes": N,
        "time_to_success_s": round(sum(ts) / len(ts), 2) if ts else None,
        "return_mean": round(sum(e[2] for e in done_eps) / max(1, N), 3),
        "failures": {"ended_by_a_failure": len(fails), "time_out_without_success": N - len(succ) - len(fails)},
        "terms": {k: round(v / max(1, term_cnt), 4) for k, v in term_sum.items()},
        "help_pct": round(100 * (env.curriculum[0].level if env.curriculum and hasattr(env.curriculum[0], "level") else 0.0), 1),
        "seed": seed, "device": label, "seconds": round(time.time() - t0, 1),
        "measured_on": "held-out seeds, no exploration or sensor noise" + (", with the training help" if with_help else ", no help"),
    }
    if gait is not None:
        g = gait.take()
        if g.get("walks") is not None:
            scores["gait"] = g
            if walking and not g["walks"]:
                scores["score"] = round(scores["score"] * 0.5, 1)       # not a walk: half the score, and why
                ctx.log("The gait is not a walk: %s. The score counts half." % "; ".join(g["problems"]))
            else:
                ctx.log("Gait: %.1f steps a second, feet taking turns %s, sliding %s, rising %.0f cm." % (
                    g["steps_per_s"], "%.0f%%" % g["alternate_pct"] if g.get("alternate_pct") is not None else "–",
                    "%.0f cm/s" % g["slip_cm_s"] if g.get("slip_cm_s") is not None else "–", g.get("lift_cm") or 0))
    if env.drive is not None:
        import rl_actuator
        scores["motors"] = env.motor_report(rl_actuator.groups_of(task))
    if env.terrain is not None:
        by = {}
        rows = env.terrain.L["rows"]
        for e_ in done_eps:
            kind, row = e_[5]
            d = by.setdefault(kind, {"episodes": 0, "success": 0, "by_difficulty": {}})
            d["episodes"] += 1
            d["success"] += int(e_[0])
            band = "easy" if row < rows / 3 else ("medium" if row < 2 * rows / 3 else "hard")
            b = d["by_difficulty"].setdefault(band, [0, 0])
            b[0] += 1
            b[1] += int(e_[0])
        scores["terrain"] = {k: {"episodes": v["episodes"], "success_pct": round(100.0 * v["success"] / max(1, v["episodes"]), 1),
                                 "by_difficulty": {b: {"episodes": x[0], "success_pct": round(100.0 * x[1] / max(1, x[0]), 1)} for b, x in sorted(v["by_difficulty"].items())}}
                             for k, v in sorted(by.items())}
        for k, v in scores["terrain"].items():
            ctx.log("  %-12s success %5.1f%% of %d  (%s)" % (k, v["success_pct"], v["episodes"], ", ".join("%s %.0f%%" % (b, x["success_pct"]) for b, x in v["by_difficulty"].items())))
    rl_viz.status(ctx, "Evaluated: success %.0f%% of %d attempts" % (scores["success_pct"], N))
    ctx.log("Evaluation on %s: %d attempts, success %.1f%%%s, mean return %.2f." % (
        label, N, scores["success_pct"], ", %.2f s to succeed on average" % scores["time_to_success_s"] if ts else "", scores["return_mean"]))
    algo_card = rl_policy.card(task, env, scores, {"task_digest": st.get("task_digest"), "device": st.get("device"), "steps_m": round(float(st.get("steps") or 0) / 1e6, 1),
                                                   "minutes": round(float(st.get("minutes") or 0), 1), "algorithm": "PPO"})
    return scores, algo_card
