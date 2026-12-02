"""Robot Lab · the MuJoCo model of a task: the robot file, the scene around it, and the sensors the task's terms need.

The robot file is MJCF (MuJoCo's format). Terms may ask for MuJoCo sensors the file does not have (a contact between a
foot and the floor, say): they are added to the model here, before it is compiled, so robot files stay as their makers
wrote them.
"""
import math
import json
import os
import xml.etree.ElementTree as ET

import rl_terrain


class Needs:
    """sensors the terms want added to the model: name -> MJCF element (tag, attributes)"""

    def __init__(self):
        self.sensors = {}

    def sensor(self, name, tag, **attrs):
        self.sensors.setdefault(name, (tag, {k: str(v) for k, v in attrs.items()}))
        return name


def find_file(files, name):
    """the input file called name (by its file name; folders are not kept on the way to the worker)"""
    want = os.path.basename(str(name))
    for f in files:
        if os.path.basename(f) == want:
            return f
    return None


def build(task, files, needs=None, log=None):
    """(MjModel, extra): the robot in its scene, ready to simulate; extra: {"xml", "terrain": (spec, heights, layout) or None}"""
    import mujoco
    rob = task["robot"]
    path = find_file(files, rob["file"])
    if not path:
        raise ValueError("The robot file %s is not among the files given to the block (wire the project's assets in: %s)." % (rob["file"], rob["file"]))
    root = ET.parse(path).getroot()
    if root.tag != "mujoco":
        raise ValueError("%s is not an MJCF (MuJoCo) file." % rob["file"])
    folder = os.path.dirname(path)
    # meshes and textures: the files came flat into one folder, so look for them there
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    for key in ("meshdir", "texturedir", "assetdir"):
        if key in comp.attrib:
            comp.set(key, folder)
    if not any(k in comp.attrib for k in ("meshdir", "assetdir")):
        comp.set("assetdir", folder)
    for el in root.iter():
        f = el.get("file")
        if f and el.tag in ("mesh", "texture", "hfield", "skin"):
            el.set("file", os.path.basename(f))
    scene = task.get("scene") or {}
    terrain = rl_terrain.spec(scene)
    # a floor, unless the file has one (a terrain replaces it)
    wb = root.find("worldbody")
    if wb is None:
        raise ValueError("%s has no worldbody." % rob["file"])
    has_floor = any(g.get("type") == "plane" for g in root.iter("geom"))
    drive = motors(root, rob.get("actuators"), rob["file"])
    if terrain:
        for g in list(wb.findall("geom")):
            if g.get("type") == "plane":
                wb.remove(g)
    elif scene.get("floor", "flat") == "flat" and not has_floor:
        ET.SubElement(wb, "geom", name="floor", type="plane", size="0 0 0.05", pos="0 0 0", condim="3",
                      friction="%g 0.005 0.0001" % float(scene.get("friction", 0.8)))
    # objects of the scene (scene.items, kind "prop"): models from the project's files that robots collide with
    props = [it for it in (scene.get("items") or []) if isinstance(it, dict) and it.get("kind") == "prop"]
    if props:
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        free = []      # movable objects: their free joints come after the robot's, so keyframes get their poses appended
        for i, it in enumerate(props):
            xyz = [float(v) for v in (list(it.get("position") or [0, 0, 0]) + [0, 0, 0])[:3]]
            rpy = [math.radians(float(v)) for v in (list(it.get("rpy_deg") or [0, 0, 0]) + [0, 0, 0])[:3]]
            quat = _quat_xyz(rpy)
            pos, qs = " ".join("%g" % v for v in xyz), " ".join("%.6g" % v for v in quat)
            model = str(it.get("model") or "").strip()
            if model.lower().endswith(".prop.json"):
                f = find_file(files, model)
                if not f:
                    raise ValueError("scene.items[%d]: the object %s is not among the files given to the block (put it, with its .glb, in the project folder's models/)." % (i, model))
                movable = _prop_body(wb, "prop_%d" % i, f, pos, qs, it, scene)
                if movable:
                    free.append(xyz + quat)
                continue
            attrs = {"name": "prop_%d" % i, "pos": pos, "quat": qs, "condim": "3",
                     "friction": "%g 0.005 0.0001" % float(it.get("friction", scene.get("friction", 0.8)))}
            if not it.get("collide", True):
                attrs.update(contype="0", conaffinity="0")
            if model:
                f = find_file(files, model)
                if not f or not f.lower().endswith((".obj", ".stl", ".msh")):
                    raise ValueError("scene.items[%d]: the object %s must be an OBJ or STL file, or a .prop.json object, among the files given to the block (put it in the project folder's models/)." % (i, model))
                sc = it.get("scale", 1.0)
                sc = sc if isinstance(sc, list) else [sc, sc, sc]
                ET.SubElement(asset, "mesh", name="prop_mesh_%d" % i, file=os.path.abspath(f), scale=" ".join("%g" % float(v) for v in sc))
                attrs.update(type="mesh", mesh="prop_mesh_%d" % i)
            else:
                size = [float(v) for v in (list(it.get("size") or [1, 1, 1]) + [1, 1, 1])[:3]]
                attrs.update(type="box", size="%g %g %g" % (size[0] / 2, size[1] / 2, size[2] / 2))
            ET.SubElement(wb, "geom", **attrs)
        if free:
            extra = " " + " ".join("%.6g" % v for pose in free for v in pose)
            for key in root.iter("key"):
                if key.get("qpos"):
                    key.set("qpos", key.get("qpos").strip() + extra)
                if key.get("qvel"):
                    key.set("qvel", key.get("qvel").strip() + " 0" * (6 * len(free)))
    if needs is not None and needs.sensors:
        sens = root.find("sensor")
        if sens is None:
            sens = ET.SubElement(root, "sensor")
        have = {s.get("name") for s in sens}
        for name, (tag, attrs) in needs.sensors.items():
            if name not in have:
                if attrs.get("geom2") == "floor":
                    # the ground is every geom of the world body (a terrain comes in pieces)
                    attrs = {k: v for k, v in attrs.items() if k != "geom2"}
                    attrs["body2"] = "world"
                ET.SubElement(sens, tag, name=name, **attrs)
    if terrain:
        # the contact sensors name the floor, which the terrain adds after: a placeholder plane keeps the XML valid
        ET.SubElement(wb, "geom", name="floor", type="plane", size="1 1 0.05", pos="0 0 -50")
    xml = ET.tostring(root, encoding="unicode")
    try:
        if terrain:
            sp = mujoco.MjSpec.from_string(xml)
            H, layout = rl_terrain.heights(terrain)
            rl_terrain.add_to_spec(sp, terrain, H, layout)
            m = sp.compile()
            extra = {"terrain": (terrain, H, layout)}
        else:
            m = mujoco.MjModel.from_xml_string(xml)
            extra = {"terrain": None}
    except Exception as e:      # noqa: BLE001
        raise ValueError("MuJoCo could not compile %s: %s" % (rob["file"], e))
    if scene.get("timestep"):
        m.opt.timestep = float(scene["timestep"])
    extra["xml"] = xml
    extra["drive"] = drive or {}
    return m, extra



def _quat_xyz(rpy):
    """w x y z of a rotation about x, then y, then z (fixed axes), in radians"""
    def q(axis, a):
        v = [0.0, 0.0, 0.0]
        v[axis] = math.sin(a / 2)
        return [math.cos(a / 2)] + v

    def mul(a, b):
        return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]
    return mul(q(2, rpy[2]), mul(q(1, rpy[1]), q(0, rpy[0])))


def _prop_body(wb, name, path, pos, quat, it, scene):
    """An EsaSim object (.prop.json): a body with its collision shapes, each with its mass, friction and softness;
    a free body when the object is movable (unless the item says "fixed": true). Returns whether it moves."""
    with open(path) as fh:
        p = json.load(fh)
    if p.get("format") != "esasim.prop/1" or not p.get("geoms"):
        raise ValueError("%s is not an EsaSim object (format esasim.prop/1 with geoms)." % os.path.basename(path))
    ph = p.get("physics") or {}
    movable = bool(ph.get("movable")) and not it.get("fixed", False)
    body = ET.SubElement(wb, "body", name=name, pos=pos, quat=quat)
    if movable:
        ET.SubElement(body, "freejoint", name=name + "_free")
    con = ph.get("contact") or {}
    solimp = " ".join("%g" % float(v) for v in (con.get("solimp") or [0.9, 0.95, 0.001]))
    k = float(it.get("mass_scale", 1.0))
    for j, g in enumerate(p["geoms"]):
        fr = list(g.get("friction") or [scene.get("friction", 0.8), 0.005, 0.0001])
        if "friction" in it:
            fr[0] = float(it["friction"])
        a = {"name": "%s_g%d" % (name, j), "pos": " ".join("%g" % float(v) for v in g["pos"]),
             "friction": " ".join("%g" % float(v) for v in fr), "solref": " ".join("%g" % float(v) for v in (g.get("solref") or [0.02, 1])),
             "solimp": solimp, "condim": str(int(con.get("condim", 4 if movable else 3))), "mass": "%g" % max(float(g.get("mass_kg", 0.001)) * k, 1e-4)}
        if g["type"] == "box":
            a.update(type="box", size=" ".join("%g" % float(v) for v in g["half_size"]))
        elif g["type"] == "cylinder":
            a.update(type="cylinder", size="%g %g" % (float(g["radius"]), float(g["half_height"])))
        else:
            raise ValueError("%s: shape %s is not a box or a cylinder." % (os.path.basename(path), g["type"]))
        if g.get("euler"):
            a["quat"] = " ".join("%.6g" % v for v in _quat_xyz([float(v) for v in g["euler"]]))
        if not it.get("collide", True):
            a.update(contype="0", conaffinity="0")
        ET.SubElement(body, "geom", **a)
    return movable

def motors(root, rules, fname=""):
    """the task's motors: position servos with its gains on the joints each rule names (a regular expression).

    "actuators": [{"joints": ".*_hip_.*|.*_knee_joint", "kp": 150, "kv": 5, "effort": 200, "armature": 0.01}, ...]
    A rule replaces the file's actuators on those joints; effort limits the force (else the file's limit, if any).
    A rule with "motor" (a model of rl_actuator, filled in from the profile) drives its joints by torque instead: a
    motor actuator up to the motor's peak torque, the joints get its rotor inertia, friction and damping, and the PD law
    runs in the simulation (rl_actuator.Drive). Returns {joint: {"motor", "kp", "kv"}} for those joints.
    """
    import re
    if not rules:
        return {}
    drive = {}
    joints = [j.get("name") for j in root.iter("joint") if j.get("name") and j.get("type", "hinge") in ("hinge", "slide")]
    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")
    old = {a.get("joint"): a for a in list(act) if a.get("joint")}
    order = [a.get("joint") for a in list(act) if a.get("joint")]
    done = {}
    for i, r in enumerate(rules):
        pat = re.compile(str(r.get("joints", ".*")))
        hit = [j for j in joints if pat.fullmatch(j) and j not in done]
        if not hit:
            raise ValueError("robot.actuators[%d]: no joint of %s matches %s." % (i, fname, r.get("joints")))
        for j in hit:
            done[j] = r
    for j, r in done.items():
        a = old.get(j)
        lim = None
        if a is not None:
            lim = a.get("forcerange") or (a.get("ctrlrange") if a.tag == "motor" else None)
            act.remove(a)
        nm = a.get("name") if a is not None and a.get("name") else j
        mot = r.get("motor") if isinstance(r.get("motor"), dict) else None
        if mot:
            pk = float(r.get("effort") or mot["torque"]["peak_nm"])
            # a torque actuator whose damping (-kv * speed) MuJoCo applies itself, implicitly (stable on light links);
            # the stiffness part and the torque-speed limit come from rl_actuator's law at every physics step
            el = ET.SubElement(act, "general", name=nm, joint=j, gaintype="fixed", gainprm="1", biastype="affine",
                               biasprm="0 0 %g" % -float(r.get("kv", 5)), ctrllimited="true", ctrlrange="%g %g" % (-pk * 3, pk * 3),
                               forcelimited="true", forcerange="%g %g" % (-pk * 1.5, pk * 1.5))
            drive[j] = {"motor": mot, "kp": float(r.get("kp", 100)), "kv": float(r.get("kv", 5)), "effort": r.get("effort")}
            r = dict(r)
            for k_, mk in (("armature", "rotor_inertia_kgm2"), ("damping", "damping_nms"), ("friction", "friction_nm")):
                if r.get(k_) is None and mot.get(mk) is not None:
                    r[k_] = mot[mk]
        else:
            attrs = {"name": nm, "joint": j, "kp": "%g" % float(r.get("kp", 100)), "kv": "%g" % float(r.get("kv", 5))}
            if r.get("effort") is not None:
                e = float(r["effort"])
                attrs["forcerange"] = "%g %g" % (-e, e)
            elif lim:
                attrs["forcerange"] = lim
            el = ET.SubElement(act, "position", **attrs)
        el.set("_order", str(order.index(j) if j in order else len(order) + joints.index(j)))
        if r.get("armature") is not None or r.get("damping") is not None or r.get("friction") is not None:
            for jel in root.iter("joint"):
                if jel.get("name") == j:
                    if r.get("armature") is not None:
                        jel.set("armature", "%g" % float(r["armature"]))
                    if r.get("damping") is not None:
                        jel.set("damping", "%g" % float(r["damping"]))
                    if r.get("friction") is not None:
                        jel.set("frictionloss", "%g" % float(r["friction"]))
    # the file's order of motors (the policy's joint order) stays; motors on joints that had none come after
    new = {a.get("joint"): a for a in list(act) if a.get("_order") is not None}
    items = list(act)
    for a in items:
        act.remove(a)
    final = [a for a in items if a.get("_order") is None]
    pos = {j: i for i, j in enumerate(order)}
    out = [None] * len(order)
    rest = []
    for a in final:
        j = a.get("joint")
        if j in pos:
            out[pos[j]] = a
        else:
            rest.append(a)
    for j, a in new.items():
        if j in pos:
            out[pos[j]] = a
        else:
            rest.append(a)
    rest_sorted = [a for a in rest if a.get("joint") not in new] + sorted([a for a in rest if a.get("joint") in new], key=lambda a: joints.index(a.get("joint")))
    for a in [x for x in out if x is not None] + rest_sorted:
        a.attrib.pop("_order", None)
        act.append(a)
    return drive


def describe(m):
    """what the model has, for the task report and the dashboard"""
    import mujoco
    nm = lambda t, i: mujoco.mj_id2name(m, t, i) or ("#%d" % i)   # noqa: E731
    O = mujoco.mjtObj
    jt = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
    return {
        "bodies": [nm(O.mjOBJ_BODY, i) for i in range(1, m.nbody)],
        "joints": [{"name": nm(O.mjOBJ_JOINT, i), "type": jt.get(int(m.jnt_type[i]), "?"),
                    "range": [round(float(m.jnt_range[i][0]), 4), round(float(m.jnt_range[i][1]), 4)] if m.jnt_limited[i] else None}
                   for i in range(m.njnt)],
        "actuators": [{"name": nm(O.mjOBJ_ACTUATOR, i), "joint": nm(O.mjOBJ_JOINT, int(m.actuator_trnid[i][0])),
                       "ctrlrange": [round(float(m.actuator_ctrlrange[i][0]), 4), round(float(m.actuator_ctrlrange[i][1]), 4)] if m.actuator_ctrllimited[i] else None}
                      for i in range(m.nu)],
        "sites": [nm(O.mjOBJ_SITE, i) for i in range(m.nsite)],
        "sensors": [nm(O.mjOBJ_SENSOR, i) for i in range(m.nsensor)],
        "cameras": [nm(O.mjOBJ_CAMERA, i) for i in range(m.ncam)],
        "keyframes": [nm(O.mjOBJ_KEY, i) for i in range(m.nkey)],
        "mass_kg": round(float(sum(m.body_mass)), 2),
        "timestep_s": float(m.opt.timestep),
        "dof": int(m.nv),
    }
