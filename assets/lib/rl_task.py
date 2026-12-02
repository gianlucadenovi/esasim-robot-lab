"""Robot Lab · the robot task file (format esasim.robot-task/1): reading it, filling in defaults, and checking it.

A check either passes or says, in plain words, what is wrong and how to fix it: the dashboard shows these messages
next to the setting, and agents read them through MCP.
"""
import copy
import hashlib
import json

import rl_terms as T
import rl_terms_more  # noqa: F401  (terms added to the catalog: standing quietly when asked to stand)

FORMAT = "esasim.robot-task/1"

DEFAULTS = {
    "scene": {"floor": "flat", "friction": 0.8},
    "control": {"rate_hz": 50},
    "actions": {"type": "joint_position", "scale": 0.5, "clip": 5.0},
    "observations": {},
    "conditions": {},
    "rewards": [],
    "terminations": [{"term": "time_out", "seconds": 10}],
    "events": {"startup": [], "reset": [], "interval": []},
    "curriculum_terms": [],
    "success": {},
    "training": {"algorithm": "ppo", "environments": "auto", "minutes": 30, "horizon": 24, "hidden": [512, 256, 128],
                 "learning_rate": 3e-4, "schedule": "fixed", "epochs": 5, "minibatches": 4, "gamma": 0.99, "lam": 0.95,
                 "clip": 0.2, "entropy": 0.001, "desired_kl": 0.01, "init_std": 0.25, "noise_scale": 1.0, "reward_floor": None,
                 "backend": "auto", "cpu_environments_max": 512, "seed": 1},
    "evaluation": {"episodes": 200, "seed": 1000},
}

PRESETS = {
    "locomotion": {"horizon": 24, "hidden": [512, 256, 128], "learning_rate": 3e-4, "epochs": 5, "minibatches": 4, "init_std": 0.25},
    "standup": {"horizon": 32, "hidden": [512, 256, 128], "learning_rate": 3e-4, "epochs": 5, "minibatches": 4, "init_std": 0.25},
    "manipulation": {"horizon": 24, "hidden": [256, 128, 64], "learning_rate": 5e-4, "epochs": 5, "minibatches": 4, "init_std": 0.5},
}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load(text_or_dict, files=None, rule="warn", log=None):
    """the task with every default filled in; raises ValueError with what to fix. With the files given to a block,
    the robot's profile (robots/<robot>/<robot>.profile.json) fills in what the task leaves to it (rl_profile)."""
    raw = json.loads(text_or_dict) if isinstance(text_or_dict, (str, bytes)) else text_or_dict
    if not isinstance(raw, dict):
        raise ValueError("A task file is a JSON object.")
    if raw.get("format") not in (None, FORMAT):
        raise ValueError("This file is %s, not a robot task (%s)." % (raw.get("format"), FORMAT))
    if files is not None:
        import rl_profile
        pr = rl_profile.find(files, raw)
        if pr is None and raw.get("observations") in (None, "profile"):
            raise ValueError("observations: the task takes them from the robot profile, but there is no profile for %s among the files." % (raw.get("robot") or {}).get("file"))
        import rl_actuator
        raw = rl_profile.expand(raw, pr, rule, log, motors=rl_actuator.load_all(files))
    elif raw.get("observations") == "profile":
        raise ValueError("observations: \"profile\" takes them from the robot profile, which only a block given the project's files can read.")
    if not raw.get("robot") or not raw["robot"].get("file"):
        raise ValueError("robot.file: name the robot's MJCF file (in the project's assets).")
    task = merge(DEFAULTS, raw)
    tr = raw.get("training") or {}
    if tr.get("preset"):
        if tr["preset"] not in PRESETS:
            raise ValueError("training.preset %s does not exist (presets: %s)." % (tr["preset"], ", ".join(PRESETS)))
        task["training"] = merge(merge(DEFAULTS["training"], PRESETS[tr["preset"]]), tr)
    task["format"] = FORMAT
    check(task)
    return task


def check(task):
    """every term exists and has only settings it knows; every condition named is defined"""
    problems = []

    def need(kind, name, params, where):
        try:
            T.params_of(kind, name, params)
        except ValueError as e:
            problems.append("%s: %s" % (where, e))

    conds = task.get("conditions") or {}
    for name, c in conds.items():
        need("condition", c.get("term"), c.get("params"), "conditions.%s" % name)
    for grp, items in (task.get("observations") or {}).items():
        for i, o in enumerate(items):
            need("observation", o.get("term"), o.get("params"), "observations.%s[%d]" % (grp, i))
    if not (task.get("observations") or {}).get("policy"):
        problems.append("observations.policy: list what the policy reads (joint_pos, joint_vel, projected_gravity…).")
    for i, r in enumerate(task.get("rewards") or []):
        need("reward", r.get("term"), r.get("params"), "rewards[%d]" % i)
        if r.get("when") and r["when"] not in conds:
            problems.append("rewards[%d].when: no condition called %s (define it under conditions)." % (i, r["when"]))
        if not isinstance(r.get("weight", 1.0), (int, float)):
            problems.append("rewards[%d].weight: a number." % i)
    if not task.get("rewards"):
        problems.append("rewards: a task needs at least one reward term.")
    for i, t in enumerate(task.get("terminations") or []):
        given = dict(t.get("params") or {})
        for k in ("seconds", "name", "success"):
            if k in t:
                given[k] = t[k]
        need("termination", t.get("term"), given, "terminations[%d]" % i)
        if t.get("term") == "condition" and given.get("name") not in conds:
            problems.append("terminations[%d]: no condition called %s." % (i, given.get("name")))
    if not any(t.get("term") == "time_out" for t in task.get("terminations") or []):
        problems.append("terminations: add a time_out, or attempts never end.")
    for when in ("startup", "reset", "interval"):
        for i, x in enumerate((task.get("events") or {}).get(when, [])):
            need("event", x.get("term"), x.get("params"), "events.%s[%d]" % (when, i))
    for i, c in enumerate(task.get("curriculum_terms") or []):
        need("curriculum", c.get("term"), c.get("params"), "curriculum_terms[%d]" % i)
    suc = task.get("success") or {}
    if suc.get("condition") and suc["condition"] not in conds:
        problems.append("success.condition: no condition called %s." % suc["condition"])
    if problems:
        raise ValueError("The task file has %d problem%s:\n- %s" % (len(problems), "" if len(problems) == 1 else "s", "\n- ".join(problems)))


def needs(task):
    """the MuJoCo sensors the task's terms add to the model"""
    import rl_model
    nd = rl_model.Needs()
    groups = [("condition", c["term"], c.get("params")) for c in (task.get("conditions") or {}).values()]
    groups += [("observation", o["term"], o.get("params")) for items in (task.get("observations") or {}).values() for o in items]
    groups += [("reward", r["term"], r.get("params")) for r in task.get("rewards") or []]
    for kind, name, given in groups:
        t = T.CATALOG[kind][name]
        if t["needs"]:
            t["needs"](nd, T.params_of(kind, name, given))
    return nd


def digest(task):
    """a short fingerprint of the task: a policy names the exact task that made it"""
    return hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()[:12]
