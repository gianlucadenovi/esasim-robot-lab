# ── EsaSim block ──────────────────────────────────────────────────────
# Robot replay to frames (ws-robot-replay-to-frames) · version 2 · worker block, Python: def run(ctx)
# A robot's recorded motion (MuJoCo qpos, esasim.robot-replay/1) as frames the 3D views play: a sample animation to ship with a robot.
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-11-30
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   model       Files (xml, stl, obj, json) Robot · several · The MJCF, its meshes and its .robot.json view model
#   replay      Files (json)              Replay · several · esasim.robot-replay/1
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   frames      Files (json)              Animation · <name>.frames.json and <name>.replay.json
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   name        text      Name = "robot.walk"
#   fps         number    Frames a second = 25
#   seconds     number    At most (seconds) = 20
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages mujoco>=3.3,<4, numpy (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Robot replay to frames: a robot's recorded motion (MuJoCo qpos per frame) as the frames the 3D views play back.

The joint angles are given in the order of the robot's view model (esasim.robot/1), relative to the model's rest pose
(qpos0), as Robot Lab's live poses are; the base's position and orientation (x, y, z, w) come from its free joint.
"""
import json
import os
import shutil


def run(ctx):
    import mujoco
    import xml.etree.ElementTree as ET
    p = ctx.params
    files = [f.path for f in (ctx.inputs.get("model") or [])]
    reps = [f.path for f in (ctx.inputs.get("replay") or []) if not f.path.lower().endswith(".robot.json")]
    reps.sort(key=lambda f: 0 if "replay" in os.path.basename(f).lower() else 1)
    xmls = [f for f in files if f.lower().endswith(".xml")]
    views = [f for f in files if f.lower().endswith(".robot.json")]
    if not xmls or not views or not reps:
        raise ValueError("Wire the robot's .xml (with its meshes), its .robot.json and a replay.")
    path = xmls[0]
    folder = os.path.dirname(path)
    root = ET.parse(path).getroot()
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
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with open(views[0], encoding="utf-8") as fh:
        view = json.load(fh)
    with open(reps[0], encoding="utf-8") as fh:
        rep = json.load(fh)
    if rep.get("format") != "esasim.robot-replay/1" or not rep.get("qpos"):
        raise ValueError("%s is not an esasim.robot-replay/1 file." % os.path.basename(reps[0]))
    # the joints of the view model, each with its qpos address and rest value
    adr = []
    for j in view.get("joints") or []:
        if j.get("type") == "fixed":
            adr.append(None)
            continue
        try:
            jid = m.joint(j["name"]).id
        except Exception:      # noqa: BLE001
            raise ValueError("The view model's joint %s is not in %s." % (j["name"], os.path.basename(path)))
        a = int(m.jnt_qposadr[jid])
        adr.append((a, float(m.qpos0[a])))
    Q = rep["qpos"]
    if len(Q[0]) != m.nq:
        raise ValueError("The replay has %d values a frame; the model %d." % (len(Q[0]), m.nq))
    src_fps = float(rep.get("fps") or 50)
    fps = float(p.get("fps") or 25)
    step = max(1, int(round(src_fps / fps)))
    n = min(len(Q), int(float(p.get("seconds") or 20) * src_fps))
    frames = []
    for i in range(0, n, step):
        q = Q[i]
        w, x, y, z = q[3:7]
        frames.append({"t": round(i / src_fps, 3), "robots": {"list": [{"id": 0, "pos": [round(v, 4) for v in q[0:3]],
                       "quat": [round(x, 5), round(y, 5), round(z, 5), round(w, 5)],
                       "q": [round(q[a[0]] - a[1], 4) if a else 0.0 for a in adr]}]}})
    name = str(p.get("name") or "robot.walk").strip()
    with open(ctx.output("frames", name + ".frames.json"), "w", encoding="utf-8") as fh:
        json.dump({"format": "esasim.frames/1", "robot": os.path.basename(views[0]), "fps": round(src_fps / step, 3), "frames": frames}, fh, separators=(",", ":"))
    shutil.copy(reps[0], ctx.output("frames", name + ".replay.json"))
    ctx.log("%d frames, %.1f s, %d joints" % (len(frames), n / src_fps, len(adr)))
    return {"frames": len(frames), "seconds": round(n / src_fps, 2), "joints": len(adr)}
