# ── EsaSim block ──────────────────────────────────────────────────────
# MuJoCo model to GLB (ws-mujoco-model-to-glb) · version 3 · worker block, Python: def run(ctx)
# A robot (MJCF and its meshes) posed at a keyframe, as one GLB with its materials: for pictures, previews and catalogs.
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-11-30
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   model       Files (xml, stl, obj, msh, png) Model · several · The MJCF file and the meshes and textures it names
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   glb         Files (glb)               GLB · The posed robot, one GLB
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   model       text      Model file = ""
#   keyframe    text      Keyframe = ""
#   name        text      File name = ""
#   max_faces   number    Triangles per mesh = 20000
#   crease_deg  number    Sharp edges from (degrees) = 40
#   compact     bool      Compact = true
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages mujoco>=3.3,<4, trimesh, numpy, fast_simplification, networkx, scipy (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""MuJoCo model to GLB: a robot (MJCF and its meshes) posed at one of its keyframes, as one GLB with its materials.

For pictures (the Ray tracer), previews and catalogs: every visual geom of the model where MuJoCo puts it at that pose,
each with its material's colour, metalness, roughness and glow. Large CAD meshes are simplified (quadric edge collapse)
and keep their sharp edges sharp, so the file stays small and the shading clean. Compact (the default) stores positions
and normals as integers (glTF's KHR_mesh_quantization, read by three.js, Blender and the Ray tracer): about half the
size, with no difference to see.
"""
import math
import os


def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _simplify(V, F, target):
    import numpy as np
    if len(F) <= target:
        return V, F
    try:
        import fast_simplification
        nv, nf = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=max(0.0, min(0.99, 1.0 - target / float(len(F)))))
        if len(nf):
            return np.asarray(nv, dtype=np.float64), np.asarray(nf, dtype=np.int64)
    except Exception:       # noqa: BLE001  (not installed: kept whole)
        pass
    return V, F


def _compact_glb(parts, mats):
    """parts: [(name, V (n,3) float, N (n,3) float, F (m,3) int, material name)]; mats: {name: dict(pbr)}.
    A GLB with KHR_mesh_quantization: positions as 16-bit integers in each part's own box (the node's translation and
    one uniform scale bring them back), normals as 8-bit, indices 16-bit when they fit: about half a float GLB."""
    import json
    import struct
    import numpy as np
    blob = bytearray()
    views, accs, meshes, nodes = [], [], [], []

    def view(data, stride=None, target=None):
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if stride:
            v["byteStride"] = stride
        if target:
            v["target"] = target
        blob.extend(data)
        views.append(v)
        return len(views) - 1

    mat_names = list(mats)
    for name, V, N, F, mname in parts:
        V = np.asarray(V, dtype=np.float64)
        lo, hi = V.min(0), V.max(0)
        c = (lo + hi) / 2.0
        s = float(max((hi - lo).max() / 2.0, 1e-9))
        q = np.round((V - c) / s * 32767.0).clip(-32767, 32767).astype("<i2")
        pos = np.zeros((len(V), 4), dtype="<i2")
        pos[:, :3] = q
        qn = np.asarray(N, dtype=np.float64)
        qn = qn / np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-12)
        nrm = np.zeros((len(V), 4), dtype="i1")
        nrm[:, :3] = np.round(qn * 127.0).clip(-127, 127).astype("i1")
        big = len(V) > 65535
        idx = np.asarray(F, dtype="<u4" if big else "<u2").reshape(-1)
        a0 = len(accs)
        accs.append({"bufferView": view(pos.tobytes(), 8, 34962), "componentType": 5122, "normalized": True, "count": len(V), "type": "VEC3",
                     "min": q.min(0).astype(int).tolist(), "max": q.max(0).astype(int).tolist()})
        accs.append({"bufferView": view(nrm.tobytes(), 4, 34962), "componentType": 5120, "normalized": True, "count": len(V), "type": "VEC3"})
        accs.append({"bufferView": view(idx.tobytes(), None, 34963), "componentType": 5125 if big else 5123, "count": int(idx.size), "type": "SCALAR"})
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": a0, "NORMAL": a0 + 1}, "indices": a0 + 2, "material": mat_names.index(mname)}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1, "translation": [float(x) for x in c], "scale": [s, s, s]})
    while len(blob) % 4:
        blob.append(0)
    gl = {"asset": {"version": "2.0", "generator": "EsaSim"}, "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
          "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "materials": [mats[k] for k in mat_names],
          "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(gl, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return out


def run(ctx):
    import numpy as np
    import mujoco
    import trimesh
    p = ctx.params
    files = [f.path for f in (ctx.inputs.get("model") or [])]
    want = str(p.get("model") or "").strip()
    xmls = [f for f in files if f.lower().endswith(".xml") and (not want or os.path.basename(f) == want)]
    if not xmls:
        raise ValueError("No MJCF file (.xml)%s among the files given." % ((" called " + want) if want else ""))
    path = xmls[0]
    folder = os.path.dirname(path)
    # meshes came flat into one folder, next to the model
    import xml.etree.ElementTree as ET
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
    d = mujoco.MjData(m)
    key = str(p.get("keyframe") or "").strip()
    if m.nkey:
        k = 0
        if key:
            names = [m.key(i).name for i in range(m.nkey)]
            if key not in names:
                raise ValueError("The model has no keyframe %s (it has: %s)." % (key, ", ".join(names)))
            k = names.index(key)
        mujoco.mj_resetDataKeyframe(m, d, k)
    mujoco.mj_forward(m, d)
    ctx.progress(20, "Posed: %d bodies, %d geoms" % (m.nbody, m.ngeom))
    max_faces = int(p.get("max_faces") or 20000)
    crease = float(p.get("crease_deg") or 40)
    compact = p.get("compact", True) not in (False, "false", "0", 0, "no")
    T = mujoco.mjtGeom
    scene = trimesh.Scene()
    parts = []
    by_body = {}
    for g in range(m.ngeom):
        if int(m.geom_type[g]) == int(T.mjGEOM_PLANE) or int(m.geom_bodyid[g]) == 0:
            continue
        by_body.setdefault(int(m.geom_bodyid[g]), []).append(g)
    n = 0
    mats, gl_mats = {}, {}
    for b, gs in by_body.items():
        vis = [g for g in gs if int(m.geom_type[g]) == int(T.mjGEOM_MESH) and int(m.geom_group[g]) <= 2]
        for g in (vis or gs):
            t = int(m.geom_type[g])
            if m.geom_rgba[g][3] < 0.01 and int(m.geom_matid[g]) < 0:
                continue
            if t == int(T.mjGEOM_MESH):
                mid = int(m.geom_dataid[g])
                a, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                fa, nf = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
                V = np.array(m.mesh_vert[a:a + nv], dtype=np.float64)
                F = np.array(m.mesh_face[fa:fa + nf], dtype=np.int64)
                if F.size and F.max() >= nv:
                    F = F - a
                V, F = _simplify(V, F, max_faces)
                mesh = trimesh.Trimesh(V, F, process=False)
            else:
                s = [float(x) for x in m.geom_size[g]]
                if t == int(T.mjGEOM_BOX):
                    mesh = trimesh.creation.box(extents=[2 * s[0], 2 * s[1], 2 * s[2]])
                elif t == int(T.mjGEOM_SPHERE):
                    mesh = trimesh.creation.icosphere(subdivisions=3, radius=s[0])
                elif t == int(T.mjGEOM_CAPSULE):
                    mesh = trimesh.creation.capsule(height=2 * s[1], radius=s[0], count=[24, 12])
                elif t == int(T.mjGEOM_CYLINDER):
                    mesh = trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=32)
                elif t == int(T.mjGEOM_ELLIPSOID):
                    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
                    mesh.apply_scale(s[:3])
                else:
                    continue
            # where MuJoCo puts it at this pose (MuJoCo: z up; glTF: y up)
            M = np.eye(4)
            M[:3, :3] = np.array(d.geom_xmat[g]).reshape(3, 3)
            M[:3, 3] = d.geom_xpos[g]
            mesh.apply_transform(M)
            mesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float))
            mi = int(m.geom_matid[g])
            if mi >= 0:
                rgba = [float(x) for x in m.mat_rgba[mi]]
                metal = float(m.mat_metallic[mi]) if float(m.mat_metallic[mi]) >= 0 else 0.0
                rough = float(m.mat_roughness[mi]) if float(m.mat_roughness[mi]) >= 0 else 0.6
                glow = float(m.mat_emission[mi])
                mname = m.material(mi).name or ("material%d" % mi)
            else:
                rgba = [float(x) for x in m.geom_rgba[g]]
                metal, rough, glow, mname = 0.0, 0.6, 0.0, "rgba_%02x%02x%02x" % tuple(int(255 * c) for c in rgba[:3])
            if mname not in mats:
                lin = [_srgb_to_linear(c) for c in rgba[:3]]
                em = [min(1.0, c * glow) for c in lin] if glow > 0 else [0.0, 0.0, 0.0]
                blend = rgba[3] < 0.99
                mats[mname] = trimesh.visual.material.PBRMaterial(name=mname, baseColorFactor=[int(round(255 * c)) for c in lin] + [int(round(255 * rgba[3]))],
                                                                  metallicFactor=metal, roughnessFactor=rough, emissiveFactor=em,
                                                                  doubleSided=False, alphaMode="BLEND" if blend else "OPAQUE")
                gl_mats[mname] = {"name": mname, "pbrMetallicRoughness": {"baseColorFactor": [round(c, 5) for c in lin] + [round(rgba[3], 4)],
                                                                          "metallicFactor": round(metal, 4), "roughnessFactor": round(rough, 4)},
                                  "emissiveFactor": [round(c, 5) for c in em], "alphaMode": "BLEND" if blend else "OPAQUE"}
            # sharp edges stay sharp: vertices split where faces meet at more than the crease angle
            if len(mesh.faces) > 12:
                mesh = trimesh.graph.smooth_shade(mesh, angle=math.radians(crease))
            normals = np.asarray(mesh.vertex_normals)
            name = (m.geom(g).name or (m.body(b).name + "_%d" % g))
            if compact:
                parts.append((name, np.asarray(mesh.vertices), normals, np.asarray(mesh.faces), mname))
            else:
                # the normals go into the file: without them a viewer shades every triangle flat
                mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, vertex_normals=normals, process=False)
                mesh.visual = trimesh.visual.TextureVisuals(material=mats[mname])
                scene.add_geometry(mesh, node_name=name, geom_name=name)
            n += 1
    if not n:
        raise ValueError("The model has nothing to draw.")
    out = str(p.get("name") or "").strip() or os.path.splitext(os.path.basename(path))[0] + ".preview.glb"
    if not out.lower().endswith(".glb"):
        out += ".glb"
    dest = ctx.output("glb", out)
    with open(dest, "wb") as f:
        f.write(_compact_glb(parts, gl_mats) if compact else scene.export(file_type="glb", include_normals=True))
    size = os.path.getsize(dest)
    faces = sum(len(x[3]) for x in parts) if compact else sum(len(gm.faces) for gm in scene.geometry.values())
    ctx.log("%s: %d parts, %d triangles, %d materials, %.1f MB%s" % (out, n, faces, len(mats), size / 1e6, " (compact)" if compact else ""))
    ctx.progress(100, "Wrote %s" % out)
    return {"parts": n, "triangles": faces, "materials": len(mats), "bytes": size, "compact": compact}
