# ── EsaSim block ──────────────────────────────────────────────────────
# Robot Lab · Evaluate (ws-robot-lab-evaluate) · version 6 · worker block, Python: def run(ctx)
# Scores a Robot Lab policy on its task's own test: held-out seeds, no exploration or sensor noise, no curriculum help; the first attempts play live in 3D, in real time; writes the scores and the policy
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-11-29
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   files       Files (py, xml, json, stl, obj, png) Files · several · The Robot Lab library, the robot and the task files
#   policy      Files (pt)                Policy · The Robot Lab policy (policy.pt) to score
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   scores      Metrics (json)            Scores · scores.json
#   card        Files (json, md)          Policy card · card.json and README.md with these scores
#   view        Files (json)              3D view files · <robot>.robot.json and <task>.scene.json
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   task        text      Task = ""
#   episodes    number    Attempts = 200
#   seed        number    Seed = 1000
#   environments number    Robots at once = 0
#   show        number    Robots shown in 3D = 4
#   backend     select    Backend = "Auto" of Auto | NVIDIA | CPU
#   with_help   bool      With the training help = false
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, mujoco>=3.3,<4, mujoco-warp>=3.5,<4, warp-lang (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

def _robotlab(ctx):
    """the Robot Lab library and the task, from the project's assets wired to Files"""
    import importlib
    import os
    import sys
    files = [f.path for f in (ctx.inputs.get("files") or [])]
    lib = next((p for p in files if os.path.basename(p) == "rl_task.py"), None)
    if not lib:
        raise RuntimeError("The Robot Lab library is not wired in: connect a Project assets block with lib/*.py (and the robot and task files) to Files.")
    d = os.path.dirname(lib)
    if d not in sys.path:
        sys.path.insert(0, d)
    for m in [k for k in sys.modules if k.startswith("rl_")]:
        del sys.modules[m]          # (the library as wired in for this run, not one loaded before)
    rl_task = importlib.import_module("rl_task")      # (the library comes with the files, not from pip)
    name = str(ctx.params.get("task") or "").strip()
    tasks = [p for p in files if p.endswith(".task.json")]
    if not tasks:
        raise RuntimeError("No task file (*.task.json) among the files wired to Files.")
    if name:
        pick = next((p for p in tasks if os.path.basename(p) in (name, name + ".task.json")), None)
        if not pick:
            raise RuntimeError("No task file called %s (wired in: %s)." % (name, ", ".join(os.path.basename(p) for p in tasks)))
    elif len(tasks) == 1:
        pick = tasks[0]
    else:
        raise RuntimeError("Several task files are wired in (%s): name one in Task." % ", ".join(os.path.basename(p) for p in tasks))
    with open(pick, encoding="utf-8") as f:
        task = rl_task.load(f.read(), files=files, log=ctx.log)
    ctx.log("Task file %s." % os.path.basename(pick))
    return task, files


def run(ctx):
    task, files = _robotlab(ctx)
    import importlib
    rl_eval, rl_policy = importlib.import_module("rl_eval"), importlib.import_module("rl_policy")
    pols = [f.path for f in (ctx.inputs.get("policy") or []) if f.path.endswith(".pt")]
    if not pols:
        raise RuntimeError("No policy came to Policy: the block wired to it found no .pt file (check its path, e.g. h1/policies/%s/policy.pt, and that this scenario has been trained)." % (task.get("name") or "<scenario>"))
    p = ctx.params
    ov = {"episodes": p.get("episodes") or None, "seed": p.get("seed") or None, "environments": p.get("environments") or None,
          "backend": (p.get("backend") or "auto").lower(), "with_help": bool(p.get("with_help")), "show": p.get("show") if p.get("show") is not None else 4}
    scores, card = rl_eval.evaluate(ctx, task, files, pols[0], ov)
    ctx.write_json("scores", "scores.json", scores)
    rl_policy.save_json(ctx.output("card", "card.json"), card)
    with open(ctx.output("card", "README.md"), "w", encoding="utf-8") as f:
        f.write(rl_policy.card_markdown(card))
    return {k: scores[k] for k in ("success_pct", "time_to_success_s", "return_mean", "episodes")}
