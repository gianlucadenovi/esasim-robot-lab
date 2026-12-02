"""Robot Lab · a trained policy as files anyone can use: the checkpoint (to continue training), the ONNX network (to run it
anywhere: ONNX Runtime on CPU, CUDA, ROCm, Core ML, OpenVINO…) and its card (what it reads, what it does, how well).
"""
import json
import time

FORMAT = "esasim.robot-policy/1"
CARD = "esasim.policy-card/1"


def obs_layout(env, group="policy"):
    """the policy's inputs in order: term, size, scale, the joints when per joint"""
    out = []
    for o, t, p in env.obs_groups[group]:
        k = int(t["size"](env, p))
        item = {"term": o["term"], "size": k}
        for key in ("scale", "clip", "noise"):
            if o.get(key) is not None:
                item[key] = o[key]
        if o.get("params"):
            item["params"] = o["params"]
        if k == env.na and o["term"] in ("joint_pos", "joint_vel", "last_action", "actuator_force"):
            item["per"] = "joint"
        out.append(item)
    return out


def actuators_of(task):
    import rl_actuator
    return rl_actuator.summary(task)


def card(task, env, scores, run_info):
    m = env.m
    return {
        "format": CARD,
        "task": {"name": task.get("name"), "description": task.get("description"), "digest": run_info.get("task_digest")},
        "robot": {"file": task["robot"]["file"], "base": m.body(env.base_body).name, "floating_base": bool(env.floating),
                  "mass_kg": round(env.weight / 9.81, 2)},
        "control": {"rate_hz": round(1.0 / env.ctrl_dt, 3), "action_type": env.act_type, "action_scale": env.act_scale,
                    "action_clip": env.act_clip, "joints": env.joint_names, "default_pose": [round(float(x), 5) for x in env.default.tolist()],
                    "target": "default_pose + action × action_scale: joint position targets" + (", which each motor follows by its PD gains (actuators: kp, kv), within its torque-speed limit" if env.drive is not None else " for the robot's position servos")},
        "inputs": {"size": env.obs_dims["policy"], "layout": obs_layout(env), "normalization": "built into the ONNX network"},
        "outputs": {"size": env.na, "meaning": "one action per joint, in the order of control.joints"},
        "actuators": actuators_of(task),
        "scores": scores,
        "training": run_info,
        "made": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "generator": "EsaSim Robot Lab",
    }


def card_markdown(c):
    s = c.get("scores") or {}
    lines = ["# Policy: %s" % (c["task"].get("name") or "robot task"), "",
             c["task"].get("description") or "", "",
             "| | |", "| --- | --- |",
             "| Robot | %s (%s kg) |" % (c["robot"]["file"], c["robot"]["mass_kg"]),
             "| Control | %s Hz, %s on %d joints |" % (c["control"]["rate_hz"], c["control"]["action_type"].replace("_", " "), len(c["control"]["joints"])),
             "| Inputs | %d numbers: %s |" % (c["inputs"]["size"], ", ".join("%s (%d)" % (x["term"], x["size"]) for x in c["inputs"]["layout"])),
             "| Score | %s |" % ("%.1f %%" % s["score"] if s.get("score") is not None else "—"),
             "| Success rate | %s |" % ("%.1f %%" % s["success_pct"] if s.get("success_pct") is not None else "—"),
             "| Trained on | %s, %s million steps in %s minutes |" % (c["training"].get("device"), c["training"].get("steps_m"), c["training"].get("minutes")),
             "| Motors | %s |" % (", ".join("%s: %s" % (a["group"], a["motor"]) for a in c.get("actuators") or []) or "position servos"),
             "", "Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.", ""]
    return "\n".join(lines)


def export_onnx(torch, algo, path, obs_dim):
    """the actor with its input normalization, as one ONNX network: observation in, action (mean) out"""
    import torch.nn as nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", algo.on.mean.detach().float().cpu().clone())
            self.register_buffer("std", algo.on.var.detach().float().cpu().sqrt().clone() + 1e-2)
            import copy
            self.actor = copy.deepcopy(algo.ac.actor).cpu().float()

        def forward(self, obs):
            return self.actor(((obs - self.mean) / self.std).clamp(-5.0, 5.0))

    net = Policy().eval()
    x = torch.zeros(1, obs_dim)
    try:
        torch.onnx.export(net, (x,), path, input_names=["obs"], output_names=["action"], dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
                          opset_version=17, dynamo=False)
    except TypeError:          # an older PyTorch: no dynamo switch
        torch.onnx.export(net, (x,), path, input_names=["obs"], output_names=["action"], dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
                          opset_version=17)
    return path


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
