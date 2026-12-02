"""Robot Lab · the robot profile (format esasim.robot-profile/1): what a robot is, once, for every scenario.

    robots/<robot>/<robot>.profile.json
    {"model": "unitree_h1.xml", "base": "pelvis",
     "body": {"feet": [...], "torso": "torso_link", "standing_height": "auto", "fall_height": 0.45, "step_height": 0.08},
     "joint_groups": {"arms": ".*_(shoulder_[a-z]+|elbow)", ...},
     "default_pose": {"knees": 0.79, ".*_elbow": 0.52},          group names or regular expressions
     "actuators": [{"group": "knees", "motor": "unitree-h1-knee", "kp": 200, "kv": 5}, ...],   motor: actuators/<id>.actuator.json (rl_actuator)
     "control": {"rate_hz": 50, "action_scale": 0.5},
     "sensors": [{"id": "imu", "type": "imu", "mount": {"link": "imu_link"}, "rate_hz": 200, "latency_ms": 2,
                  "noise": {"gyro": 0.2, "gravity": 0.05}, "outputs": ["base_ang_vel", "projected_gravity"]}, ...],
     "observations": {"policy": [{"term": "base_ang_vel", "from": "imu", "scale": 0.25}, ...], "critic": [...]}}

A scenario names its robot's model (robot.file) and the profile of that model fills in the rest, unless the scenario
gives it itself:
    robot        base, default pose, motors (from the joint groups), start height
    control      rate, action scale
    observations "observations": "profile" (or none) takes the profile's; each one read from a sensor gets the sensor's
                 noise, delay (latency) and update rate, so the policy sees what the real robot would
    anywhere     "@feet", "@torso", "@base", "@fall_height", "@step_height", "@group:<name>" in the scenario's settings
                 stand for the profile's values, so a scenario never names a joint or a body of one robot

Sensors of type "privileged" are the simulator's exact truth (a perfect height map, contact flags): fine for the
critic; in the policy they are flagged (rule "warn"), refused ("strict") or allowed ("off").
"""
import copy
import json
import os

FORMAT = "esasim.robot-profile/1"

# what each kind of sensor's noise settings mean for the observations it feeds
NOISE_OF = {
    ("imu", "base_ang_vel"): "gyro", ("imu", "projected_gravity"): "gravity",
    ("joint_encoders", "joint_pos"): "position", ("joint_encoders", "joint_vel"): "velocity",
    ("state_estimator", "base_lin_vel"): "velocity",
    ("depth_camera", "height_map"): "height_m", ("lidar", "height_map"): "height_m",
}


def find(files, task_raw):
    """the profile for a scenario: robot.profile (a file name), else the profile whose model is the scenario's robot file"""
    rob = (task_raw or {}).get("robot") or {}
    want = rob.get("profile")
    cands = [f for f in files or [] if str(f).endswith(".profile.json")]
    if want:
        hit = [f for f in cands if os.path.basename(f) == os.path.basename(str(want))]
        if not hit:
            raise ValueError("robot.profile: no profile called %s among the files (robots/<robot>/<robot>.profile.json)." % want)
        cands = hit
    for f in cands:
        try:
            with open(f, encoding="utf-8") as fh:
                p = json.load(fh)
        except (OSError, ValueError) as e:
            raise ValueError("%s is not valid JSON: %s" % (os.path.basename(f), e))
        if p.get("format") != FORMAT:
            continue
        if want or not rob.get("file") or os.path.basename(str(p.get("model") or "")) == os.path.basename(str(rob.get("file"))):
            return p
    return None


def _placeholders(x, pr):
    """"@feet" and the like replaced by the profile's values, anywhere in a scenario's settings"""
    body, groups = pr.get("body") or {}, pr.get("joint_groups") or {}

    def one(s):
        if not isinstance(s, str) or not s.startswith("@"):
            return s
        k = s[1:]
        if k == "feet":
            return list(body.get("feet") or [])
        if k in ("torso", "base"):
            return body.get("torso") if k == "torso" else pr.get("base")
        if k in ("fall_height", "step_height", "standing_height"):
            if body.get(k) is None:
                raise ValueError("%s: the robot profile has no body.%s." % (s, k))
            return body[k]
        if k.startswith("group:"):
            g = k[6:]
            if g not in groups:
                raise ValueError("%s: the robot profile has no joint group %s (its groups: %s)." % (s, g, ", ".join(groups) or "none"))
            return groups[g]
        raise ValueError("%s: not a profile value (use @feet, @torso, @base, @fall_height, @step_height, @group:<name>)." % s)

    if isinstance(x, dict):
        return {k: _placeholders(v, pr) for k, v in x.items()}
    if isinstance(x, list):
        out = []
        for v in x:
            r = _placeholders(v, pr)
            # "@feet" inside a list adds its items ([ "@torso" ] stays a list of one)
            if isinstance(v, str) and v == "@feet" and isinstance(r, list):
                out.extend(r)
            else:
                out.append(r)
        return out
    return one(x)


def expand(raw, pr, rule="warn", log=None, motors=None):
    """the scenario with the profile filled in (a new dict); raises ValueError with what to fix"""
    task = copy.deepcopy(raw)
    if not pr:
        return task
    if pr.get("format") != FORMAT:
        raise ValueError("The robot profile's format must be %s." % FORMAT)
    groups = pr.get("joint_groups") or {}
    rob = task.setdefault("robot", {})
    rob.setdefault("file", pr.get("model"))
    if pr.get("base"):
        rob.setdefault("base", pr["base"])
    if "default_pose" not in rob and pr.get("default_pose"):
        rob["default_pose"] = {groups.get(k, k): v for k, v in pr["default_pose"].items()}
    if "actuators" not in rob and pr.get("actuators"):
        acts = []
        for i, a in enumerate(pr["actuators"]):
            pat = groups.get(a.get("group")) if a.get("group") else a.get("joints")
            if not pat:
                raise ValueError("robot profile actuators[%d]: name a joint group (group) or a pattern (joints)." % i)
            row = dict({k: v for k, v in a.items() if k not in ("group", "joints")}, joints=pat)
            if a.get("motor"):
                # the motor model, from its file (actuators/<id>.actuator.json among the files)
                import rl_actuator
                m = (motors or {}).get(str(a["motor"]))
                if m is None:
                    raise ValueError("robot profile actuators[%d] (%s): no motor called %s among the files (put %s.actuator.json in the robot's actuators/ folder)." % (
                        i, a.get("group") or a.get("joints"), a["motor"], a["motor"]))
                bad = rl_actuator.problems(m)
                if bad:
                    raise ValueError("motor %s (%s): %s." % (a["motor"], m.get("_file", ""), "; ".join(bad)))
                row["motor"] = {k: v for k, v in m.items() if not k.startswith("_")}
                row["group"] = a.get("group")
            acts.append(row)
        rob["actuators"] = acts
    sh = (pr.get("body") or {}).get("standing_height")
    if sh is not None and "start_height" not in rob:
        rob["start_height"] = sh
    ctl = pr.get("control") or {}
    if ctl.get("rate_hz") and not (task.get("control") or {}).get("rate_hz"):
        task.setdefault("control", {})["rate_hz"] = ctl["rate_hz"]
    if ctl.get("action_scale") is not None and (task.get("actions") or {}).get("scale") is None:
        task.setdefault("actions", {})["scale"] = ctl["action_scale"]
    # the observations: the profile's, read through its sensors
    if task.get("observations") in (None, "profile", {}):
        po = pr.get("observations") or {}
        if not po.get("policy"):
            raise ValueError("observations: the scenario takes them from the robot profile, which lists none (observations.policy).")
        pol = copy.deepcopy(po["policy"])
        task["observations"] = {"policy": pol, "critic": copy.deepcopy(pol) + copy.deepcopy(po.get("critic") or [])}
    task = _placeholders(task, pr)
    rate = float((task.get("control") or {}).get("rate_hz") or 50)
    sensors = {s.get("id"): s for s in pr.get("sensors") or []}
    warned = []
    for grp, items in (task.get("observations") or {}).items():
        for o in items:
            src = o.get("from")
            if not src or src in ("command", "policy"):
                continue
            s = sensors.get(src)
            if s is None:
                raise ValueError("observations.%s %s: no sensor called %s in the robot profile (its sensors: %s)." % (grp, o.get("term"), src, ", ".join(sensors) or "none"))
            if o.get("term") not in (s.get("outputs") or []):
                raise ValueError("observations.%s %s: the sensor %s does not give %s (it gives %s)." % (grp, o.get("term"), src, o.get("term"), ", ".join(s.get("outputs") or []) or "nothing"))
            if s.get("type") == "privileged":
                if grp == "policy" and (o.get("term"), src) not in warned:
                    warned.append((o.get("term"), src))
                continue
            key = NOISE_OF.get((s.get("type"), o.get("term")))
            if "noise" not in o and key and (s.get("noise") or {}).get(key) is not None:
                o["noise"] = float(s["noise"][key])
            if grp == "policy":
                lat = float(s.get("latency_ms") or 0) / 1000.0
                if lat > 0:
                    o.setdefault("delay_steps", int(round(lat * rate)))
                if s.get("rate_hz"):
                    o.setdefault("hold_steps", max(1, int(round(rate / float(s["rate_hz"])))))
    if warned:
        what = ", ".join("%s (from %s)" % w for w in warned)
        if rule == "strict":
            raise ValueError("The policy reads simulator truth: %s. A real robot cannot know this; feed it from a sensor, or move it to the critic (the project's Sensors setting is strict)." % what)
        if rule != "off" and log:
            log("Note: the policy reads simulator truth: %s. A policy trained on it may fail on the real robot." % what)
    task.setdefault("profile_used", pr.get("name") or pr.get("model"))
    return task
