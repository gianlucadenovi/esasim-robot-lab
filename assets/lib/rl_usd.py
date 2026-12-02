"""Robot Lab · USD robots (NVIDIA Isaac Sim, Newton, OpenUSD) into MuJoCo.

    mjcf_path, report = convert("h1.usda", "out/", name="unitree_h1")

Reads the robot as USD Physics describes it, the standard every NVIDIA robot asset follows:
    bodies        prims with PhysicsRigidBodyAPI, placed where the stage puts them
    joints        PhysicsRevoluteJoint, PhysicsPrismaticJoint, PhysicsSphericalJoint, PhysicsFixedJoint (body0 → body1)
    mass          PhysicsMassAPI (mass, centre of mass, inertia); without it MuJoCo works it out from the shapes
    shapes        prims with PhysicsCollisionAPI: Cube, Sphere, Capsule, Cylinder, Mesh (convex hull); others draw only
    motors        MuJoCo's own layer (MjcActuator prims, as Isaac Sim 6's multiphysics assets and Newton have),
                  else PhysicsDriveAPI (stiffness and damping), else position servos with default gains
    friction      PhysicsMaterialAPI bound to a shape
Units come from the stage (metersPerUnit, kilogramsPerUnit) and a Y-up stage is turned Z-up. When a file offers a
choice of physics (a variant set with a MuJoCo or Newton variant), that variant is used.

Needs usd-core (pip install usd-core). Nothing here needs Isaac Sim or a GPU.
"""
import hashlib
import math
import os
import xml.etree.ElementTree as ET

DEFAULT_KP, DEFAULT_KV = 100.0, 5.0


def _pxr():
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    except ImportError as e:      # noqa: BLE001
        raise RuntimeError("Reading USD needs usd-core (pip install usd-core): %s" % e)
    return Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def pick_physics_variants(stage, log=None):
    """choose the MuJoCo (or Newton) variant wherever the file offers one; returns what was chosen"""
    _, _, Usd, _, _, _ = _pxr()
    chosen = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsInstanceProxy():
            continue
        vsets = prim.GetVariantSets()
        for name in vsets.GetNames():
            vs = vsets.GetVariantSet(name)
            opts = vs.GetVariantNames()
            for want in ("mujoco", "mjc", "newton"):
                hit = [o for o in opts if want in o.lower()]
                if hit:
                    if vs.GetVariantSelection() != hit[0]:
                        vs.SetVariantSelection(hit[0])
                    chosen.append("%s: %s = %s" % (prim.GetPath(), name, hit[0]))
                    break
    if log and chosen:
        log("Physics variant used: " + "; ".join(chosen))
    return chosen


class _Xf:
    """rigid transforms as (position (3,), rotation 3x3), in metres, Z up"""

    def __init__(self, Gf, mpu, yup):
        self.Gf, self.mpu, self.yup = Gf, mpu, yup

    def world(self, cache, prim):
        """(pos, rot, scale) of a prim in the (Z-up, metres) world"""
        Gf = self.Gf
        m = cache.GetLocalToWorldTransform(prim)
        t = Gf.Transform(m)
        s = t.GetScale()
        r = t.GetRotation().GetQuat()
        rot = _quat_to_mat(r.GetReal(), *r.GetImaginary())
        pos = [float(x) * self.mpu for x in t.GetTranslation()]
        if self.yup:
            R = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]          # Y up → Z up: (x, y, z) → (x, −z, y)
            pos = _mv(R, pos)
            rot = _mm(R, rot)
        return pos, rot, [float(x) for x in s]


def _quat_to_mat(w, x, y, z):
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def _mat_to_quat(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2
        q = [(R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s]
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2
        q = [(R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s]
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2
        q = [(R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s]
    if q[0] < 0:
        q = [-v for v in q]
    return q


def _mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _mv(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def _T(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def _rel(parent, child):
    """child's pose in parent's frame"""
    (pp, pr), (cp, cr) = parent, child
    prT = _T(pr)
    return _mv(prT, [cp[i] - pp[i] for i in range(3)]), _mm(prT, cr)


def _fmt(v, nd=6):
    out = []
    for x in v:
        t = ("%.*f" % (nd, float(x))).rstrip("0").rstrip(".")
        out.append("0" if t in ("", "-0") else t)
    return " ".join(out)


def _qstr(R):
    q = _mat_to_quat(R)
    return None if abs(q[0] - 1) < 1e-9 else _fmt(q, 8)


_AXIS = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}
# a MuJoCo capsule or cylinder runs along its z axis: how to turn z onto a USD axis
_ALONG = {"X": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], "Y": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "Z": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}


def _attr(prim, name, default=None):
    a = prim.GetAttribute(name)
    if a and a.HasAuthoredValue():
        v = a.Get()
        return default if v is None else v
    return default


def _rel_targets(prim, name):
    r = prim.GetRelationship(name)
    return [str(t) for t in r.GetTargets()] if r else []


def _safe(name, used):
    base = "".join(c if (c.isalnum() or c in "_-.") else "_" for c in name) or "x"
    out, i = base, 1
    while out in used:
        i += 1
        out = "%s_%d" % (base, i)
    used.add(out)
    return out


def convert(usd_path, out_dir, name=None, fixed_base=False, self_collision=False, log=None):
    """(path of the MJCF written in out_dir, report dict). Meshes go next to it as .obj files."""
    Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade = _pxr()
    say = log or (lambda *a: None)
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise ValueError("%s could not be opened as USD." % usd_path)
    variants = pick_physics_variants(stage, say)
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    kpu = float(UsdPhysics.GetStageKilogramsPerUnit(stage) or 1.0)
    yup = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    xf = _Xf(Gf, mpu, yup)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    name = name or os.path.splitext(os.path.basename(str(usd_path)))[0]
    os.makedirs(out_dir, exist_ok=True)
    warn = []
    every = list(stage.Traverse(Usd.TraverseInstanceProxies()))

    # ── bodies and joints ─────────────────────────────────────────────────────────────────────────────────────────
    bodies = {}
    for p in every:
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and _attr(p, "physics:rigidBodyEnabled", True):
            pos, rot, _ = xf.world(cache, p)
            bodies[str(p.GetPath())] = {"prim": p, "pos": pos, "rot": rot, "children": [], "joint": None, "parent": None}
    if not bodies:
        raise ValueError("%s has no rigid bodies (PhysicsRigidBodyAPI): it is not a physics-ready robot." % os.path.basename(str(usd_path)))
    joints = [p for p in every if p.IsA(UsdPhysics.Joint)]
    kinds = {"PhysicsRevoluteJoint": "hinge", "PhysicsPrismaticJoint": "slide", "PhysicsSphericalJoint": "ball", "PhysicsFixedJoint": "weld"}

    def owner(path):
        """the rigid body a prim path belongs to (itself or the nearest above it)"""
        while path and path != "/":
            if path in bodies:
                return path
            path = path.rsplit("/", 1)[0] or "/"
        return None

    world_fixed = set()
    for j in joints:
        if _attr(j, "physics:jointEnabled", True) is False:
            continue
        if _attr(j, "physics:excludeFromArticulation", False):
            warn.append("Joint %s closes a loop (excluded from the articulation): left out." % j.GetName())
            continue
        t = j.GetTypeName()
        kind = kinds.get(t)
        b0 = _rel_targets(j, "physics:body0")
        b1 = _rel_targets(j, "physics:body1")
        p0 = owner(b0[0]) if b0 else None
        p1 = owner(b1[0]) if b1 else None
        if p1 is None and p0 is not None:      # a joint written the other way round: body0 is the child
            p0, p1 = None, p0
            b0, b1 = b1, b0
            warn.append("Joint %s has only body0: read as joining it to the world." % j.GetName())
        if p1 is None:
            continue
        if kind is None:
            warn.append("Joint %s is a %s, which is not converted: its bodies are welded." % (j.GetName(), t))
            kind = "weld"
        if p0 is None:
            if kind == "weld":
                world_fixed.add(p1)
            else:
                warn.append("Joint %s joins %s to the world: kept as a %s joint of a fixed base." % (j.GetName(), p1, kind))
                bodies[p1]["joint"] = (j, kind, b1)
                world_fixed.add(p1)
            continue
        if bodies[p1]["parent"] is not None:
            warn.append("Joint %s would give %s a second parent (a closed loop): left out." % (j.GetName(), os.path.basename(p1)))
            continue
        bodies[p1]["parent"] = p0
        bodies[p1]["joint"] = (j, kind, b1)
        bodies[p0]["children"].append(p1)
    roots = [b for b, v in bodies.items() if v["parent"] is None]
    # prefer the articulation root's tree as the main one
    roots.sort(key=lambda b: (not bodies[b]["prim"].HasAPI(UsdPhysics.ArticulationRootAPI), -_count(bodies, b)))
    if len(roots) > 1:
        warn.append("The file has %d separate body trees; each becomes its own body (%s)." % (len(roots), ", ".join(os.path.basename(r) for r in roots)))

    # ── materials (friction) ──────────────────────────────────────────────────────────────────────────────────────
    def friction_of(prim):
        try:
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        except Exception:       # noqa: BLE001
            mat = None
        if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            mp = mat.GetPrim()
            return _attr(mp, "physics:dynamicFriction", None) or _attr(mp, "physics:staticFriction", None)
        return None

    def color_of(prim):
        c = _attr(prim, "primvars:displayColor", None)
        if c is not None and len(c):
            return [float(c[0][0]), float(c[0][1]), float(c[0][2]), 1.0]
        try:
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        except Exception:       # noqa: BLE001
            mat = None
        if mat:
            for sh in Usd.PrimRange(mat.GetPrim()):
                v = _attr(sh, "inputs:diffuseColor", None) or _attr(sh, "inputs:base_color", None) or _attr(sh, "inputs:diffuse_color_constant", None)
                if v is not None:
                    return [float(v[0]), float(v[1]), float(v[2]), 1.0]
        return None

    # ── shapes ────────────────────────────────────────────────────────────────────────────────────────────────────
    meshes = {}        # hash -> mesh name
    used_names = set()
    mesh_files = []

    def mesh_asset(prim, scale):
        pts = _attr(prim, "points", None)
        cnt = _attr(prim, "faceVertexCounts", None)
        idx = _attr(prim, "faceVertexIndices", None)
        if pts is None or cnt is None or idx is None or len(pts) == 0:
            return None
        s = [scale[i] * mpu for i in range(3)]
        verts = [(p[0] * s[0], p[1] * s[1], p[2] * s[2]) for p in pts]
        tris, k = [], 0
        for c in cnt:
            f = list(idx[k:k + c])
            k += c
            for i in range(1, c - 1):
                tris.append((f[0], f[i], f[i + 1]))
        if not tris:
            return None
        h = hashlib.sha1(repr((verts[:50], len(verts), tris[:50], len(tris))).encode()).hexdigest()[:10]
        if h in meshes:
            return meshes[h]
        mname = _safe(prim.GetName(), used_names)
        fn = "%s.obj" % mname
        with open(os.path.join(out_dir, fn), "w") as f:
            f.write("# from %s\n" % prim.GetPath())
            for v in verts:
                f.write("v %.6f %.6f %.6f\n" % v)
            for a, b, c in tris:
                f.write("f %d %d %d\n" % (a + 1, b + 1, c + 1))
        meshes[h] = mname
        mesh_files.append(fn)
        return mname

    def shapes_of(bpath):
        """(collision geoms, visual geoms) under a body, stopping at bodies below it"""
        b = bodies[bpath]
        out_c, out_v = [], []
        it = iter(Usd.PrimRange(b["prim"], Usd.TraverseInstanceProxies()))
        for p in it:
            path = str(p.GetPath())
            if path != bpath and path in bodies:
                it.PruneChildren()
                continue
            if not p.IsA(UsdGeom.Gprim):
                continue
            img = UsdGeom.Imageable(p)
            purpose = img.ComputePurpose()
            coll = p.HasAPI(UsdPhysics.CollisionAPI) and _attr(p, "physics:collisionEnabled", True)
            if not coll and purpose == UsdGeom.Tokens.guide:
                continue
            pos, rot, sc = xf.world(cache, p)
            lp, lr = _rel((b["pos"], b["rot"]), (pos, rot))
            g = {"pos": lp, "rot": lr, "name": p.GetName()}
            t = p.GetTypeName()
            u = mpu
            if t == "Cube":
                size = float(_attr(p, "size", 2.0))
                g.update(type="box", size=[0.5 * size * sc[i] * u for i in range(3)])
            elif t == "Sphere":
                g.update(type="sphere", size=[float(_attr(p, "radius", 1.0)) * max(sc) * u])
            elif t in ("Capsule", "Cylinder", "Capsule_1", "Cylinder_1"):
                ax = str(_attr(p, "axis", "Z"))
                ia = "XYZ".index(ax)
                rad_sc = max(sc[i] for i in range(3) if i != ia)
                r = float(_attr(p, "radius", None) or _attr(p, "radiusBottom", None) or 0.5) * rad_sc * u
                hgt = float(_attr(p, "height", 1.0)) * sc[ia] * u
                g.update(type="capsule" if t.startswith("Capsule") else "cylinder", size=[r, 0.5 * hgt])
                g["rot"] = _mm(lr, _ALONG[ax])
            elif t == "Mesh":
                approx = str(_attr(p, "physics:approximation", "convexHull"))
                mn = mesh_asset(p, sc)
                if mn is None:
                    continue
                if coll and approx not in ("convexHull", "none", "boundingCube", "boundingSphere", "convexDecomposition", "meshSimplification", "sdf"):
                    warn.append("Shape %s asks for %s: MuJoCo uses its convex hull." % (p.GetName(), approx))
                g.update(type="mesh", mesh=mn)
            elif t == "Plane":
                continue
            else:
                if coll:
                    warn.append("Shape %s is a %s, which is not converted." % (p.GetName(), t))
                continue
            if coll:
                g["friction"] = friction_of(p)
                g["mass"] = _attr(p, "physics:mass", None) if p.HasAPI(UsdPhysics.MassAPI) else None
                out_c.append(g)
            else:
                if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                g["rgba"] = color_of(p)
                out_v.append(g)
        return out_c, out_v

    # ── motors ────────────────────────────────────────────────────────────────────────────────────────────────────
    mjc_acts = {}
    for p in every:
        if p.GetTypeName() == "MjcActuator" or any(a.startswith("mjc:target") for a in p.GetPropertyNames() if p.GetTypeName() != "MjcJoint"):
            tg = _rel_targets(p, "mjc:target")
            if tg:
                mjc_acts[tg[0]] = p

    # ── the MJCF ──────────────────────────────────────────────────────────────────────────────────────────────────
    root = ET.Element("mujoco", model=name)
    root.append(ET.Comment(" Made by Robot Lab from %s (USD Physics%s). " % (os.path.basename(str(usd_path)), ", " + "; ".join(variants) if variants else "")))
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="auto", autolimits="true", meshdir=".")
    ET.SubElement(root, "option", timestep="0.005", integrator="implicitfast")
    dflt = ET.SubElement(root, "default")
    dc = ET.SubElement(dflt, "default", **{"class": "collision"})
    ET.SubElement(dc, "geom", group="3", contype="1", conaffinity="0" if not self_collision else "1", condim="3")
    dv = ET.SubElement(dflt, "default", **{"class": "visual"})
    ET.SubElement(dv, "geom", group="2", contype="0", conaffinity="0", mass="0", density="0")
    asset = ET.SubElement(root, "asset")
    wb = ET.SubElement(root, "worldbody")
    act_el = ET.SubElement(root, "actuator")
    used_bodies, used_joints, used_geoms = set(), set(), set()
    actuated, motors = [], {"mujoco": 0, "drive": 0, "default": 0}
    lowest = [1e9]
    nbody, ncoll, nvis = [0], [0], [0]

    def add_geoms(el, bpath, wpos, wrot):
        coll, vis = shapes_of(bpath)
        for g, cls in [(g, "collision") for g in coll] + [(g, "visual") for g in vis]:
            a = {"class": cls, "type": g["type"], "name": _safe("%s_%s" % (os.path.basename(bpath), g["name"]) if cls == "collision" else g["name"] + "_vis", used_geoms)}
            if g["type"] == "mesh":
                a["mesh"] = g["mesh"]
            else:
                a["size"] = _fmt(g["size"])
            if any(abs(x) > 1e-9 for x in g["pos"]):
                a["pos"] = _fmt(g["pos"])
            q = _qstr(g["rot"])
            if q:
                a["quat"] = q
            if cls == "collision":
                if g.get("friction") is not None:
                    a["friction"] = "%g 0.005 0.0001" % float(g["friction"])
                if g.get("mass") is not None and float(g["mass"]) > 0:
                    a["mass"] = "%g" % (float(g["mass"]) * kpu)
                ncoll[0] += 1
                # the lowest point, for the standing height
                gp = [wpos[i] + _mv(wrot, g["pos"])[i] for i in range(3)]
                ext = g["size"][0] if g["type"] in ("sphere", "capsule", "cylinder") else (max(g["size"]) if g["type"] == "box" else 0.0)
                if g["type"] in ("capsule", "cylinder"):
                    zax = _mv(_mm(wrot, g["rot"]), [0, 0, 1])
                    ext += abs(zax[2]) * g["size"][1]
                lowest[0] = min(lowest[0], gp[2] - ext)
            else:
                if g.get("rgba"):
                    a["rgba"] = _fmt(g["rgba"], 3)
                nvis[0] += 1
            ET.SubElement(el, "geom", **a)

    def add_body(parent_el, bpath, parent_pose):
        b = bodies[bpath]
        nbody[0] += 1
        lp, lr = _rel(parent_pose, (b["pos"], b["rot"]))
        a = {"name": _safe(b["prim"].GetName(), used_bodies)}
        a["pos"] = _fmt(lp)
        q = _qstr(lr)
        if q:
            a["quat"] = q
        el = ET.SubElement(parent_el, "body", **a)
        p = b["prim"]
        if p.HasAPI(UsdPhysics.MassAPI):
            m = _attr(p, "physics:mass", 0.0) or 0.0
            if m > 0:
                com = _attr(p, "physics:centerOfMass", None)
                com = [float(c) * mpu for c in com] if com is not None and all(abs(c) < 1e30 for c in com) else [0, 0, 0]
                if yup and com:
                    com = [com[0], -com[2], com[1]]
                ine = _attr(p, "physics:diagonalInertia", None)
                ia = {"mass": "%g" % (m * kpu), "pos": _fmt(com)}
                if ine is not None and any(float(x) > 0 for x in ine):
                    ia["diaginertia"] = _fmt([max(1e-7, float(x) * kpu * mpu * mpu) for x in ine], 8)
                    pa = _attr(p, "physics:principalAxes", None)
                    if pa is not None:
                        qa = [pa.GetReal()] + list(pa.GetImaginary())
                        if abs(qa[0] - 1) > 1e-9:
                            ia["quat"] = _fmt(qa, 8)
                else:
                    r = 0.05
                    ia["diaginertia"] = _fmt([0.4 * m * kpu * r * r] * 3, 8)
                    warn.append("Body %s has a mass but no inertia: a small sphere's is used." % p.GetName())
                ET.SubElement(el, "inertial", **ia)
        if bpath == roots[0] and not fixed_base and b["joint"] is None:
            ET.SubElement(el, "freejoint", name="root")
        if b["joint"] is not None:
            j, kind, b1 = b["joint"]
            if kind != "weld":
                lp1 = _attr(j, "physics:localPos1", Gf.Vec3f(0, 0, 0))
                lr1 = _attr(j, "physics:localRot1", Gf.Quatf(1, 0, 0, 0))
                # the joint frame in body1's prim; body1's prim may be a child of the body (rare): through the world
                fp, fr, fs = xf.world(cache, stage.GetPrimAtPath(b1[0]))
                jpos_w = [fp[i] + _mv(fr, [float(lp1[k]) * mpu * fs[k] for k in range(3)])[i] for i in range(3)]
                jrot_w = _mm(fr, _quat_to_mat(lr1.GetReal(), *lr1.GetImaginary()))
                jp, jr = _rel((b["pos"], b["rot"]), (jpos_w, jrot_w))
                ja = {"name": _safe(j.GetName(), used_joints), "type": kind}
                if any(abs(x) > 1e-9 for x in jp):
                    ja["pos"] = _fmt(jp)
                if kind in ("hinge", "slide"):
                    ax = _mv(jr, _AXIS.get(str(_attr(j, "physics:axis", "X")), [1, 0, 0]))
                    ja["axis"] = _fmt(ax, 6)
                    lo, hi = _attr(j, "physics:lowerLimit", None), _attr(j, "physics:upperLimit", None)
                    if lo is not None and hi is not None and abs(lo) < 1e29 and abs(hi) < 1e29 and hi > lo:
                        f = math.pi / 180.0 if kind == "hinge" else mpu
                        ja["range"] = _fmt([lo * f, hi * f])
                for key, mj in (("mjc:armature", "armature"), ("physxJoint:armature", "armature"), ("mjc:damping", "damping"),
                                ("mjc:frictionloss", "frictionloss"), ("physxJoint:jointFriction", "frictionloss")):
                    v = _attr(j, key, None)
                    if v is not None and float(v) > 0 and mj not in ja:
                        ja[mj] = "%g" % float(v)
                jel = ET.SubElement(el, "joint", **ja)
                if kind in ("hinge", "slide"):
                    actuated.append((ja["name"], j, kind, jel))
        add_geoms(el, bpath, b["pos"], b["rot"])
        for c in b["children"]:
            add_body(el, c, (b["pos"], b["rot"]))

    for r in roots:
        add_body(wb, r, ([0, 0, 0], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))

    # motors: MuJoCo's own, else USD drives, else default servos
    for jname, j, kind, jel in actuated:
        jpath = str(j.GetPath())
        ap = mjc_acts.get(jpath)
        effort = _attr(j, "urdf:limit:effort", None) or _attr(j, "physxJoint:maxJointForce", None)
        if ap is not None:
            gt = str(_attr(ap, "mjc:gainType", "fixed"))
            bt = str(_attr(ap, "mjc:biasType", "none"))
            gp = list(_attr(ap, "mjc:gainPrm", []) or [])
            bp = list(_attr(ap, "mjc:biasPrm", []) or [])
            a = {"name": _safe(ap.GetName(), set()), "joint": jname}
            if gt == "fixed" and bt == "affine" and len(gp) and len(bp) >= 3 and abs(bp[1] + gp[0]) < 1e-6 * max(1, abs(gp[0])):
                tag, a["kp"], a["kv"] = "position", "%g" % gp[0], "%g" % max(0.0, -bp[2])
            elif gt in ("fixed", "none") and bt in ("none",):
                tag = "motor" if not gp or abs(gp[0] - 1) < 1e-9 else "general"
                if tag == "general":
                    a["gainprm"] = _fmt(gp)
            else:
                tag = "general"
                a.update(gaintype=gt, biastype=bt, gainprm=_fmt(gp), biasprm=_fmt(bp))
            for lo_k, hi_k, mj in (("mjc:ctrlRange:min", "mjc:ctrlRange:max", "ctrlrange"), ("mjc:forceRange:min", "mjc:forceRange:max", "forcerange")):
                lo, hi = _attr(ap, lo_k, None), _attr(ap, hi_k, None)
                if lo is not None and hi is not None and hi > lo:
                    a[mj] = _fmt([lo, hi])
            ET.SubElement(act_el, tag, **a)
            motors["mujoco"] += 1
            continue
        drv = "angular" if kind == "hinge" else "linear"
        kp = _attr(j, "drive:%s:physics:stiffness" % drv, None)
        kv = _attr(j, "drive:%s:physics:damping" % drv, None)
        fmax = _attr(j, "drive:%s:physics:maxForce" % drv, None)
        a = {"name": jname, "joint": jname}
        if kp is not None and float(kp) > 0:
            f = 180.0 / math.pi if kind == "hinge" else 1.0     # USD angular drives are per degree
            a["kp"] = "%g" % (float(kp) * f)
            a["kv"] = "%g" % (float(kv or 0.0) * f)
            motors["drive"] += 1
        else:
            a["kp"], a["kv"] = "%g" % DEFAULT_KP, "%g" % DEFAULT_KV
            motors["default"] += 1
        fm = fmax if fmax is not None and 0 < float(fmax) < 1e20 else effort
        if fm is not None and 0 < float(fm) < 1e20:
            a["forcerange"] = _fmt([-float(fm), float(fm)])
        ET.SubElement(act_el, "position", **a)
    if motors["default"]:
        warn.append("%d joints have no drive in the file: position servos with kp %g, kv %g were added (set the gains in the task's robot.actuators)." % (motors["default"], DEFAULT_KP, DEFAULT_KV))

    for fn in mesh_files:
        ET.SubElement(asset, "mesh", name=os.path.splitext(fn)[0], file=fn)
    if not len(asset):
        root.remove(asset)
    if not len(act_el):
        root.remove(act_el)
        warn.append("No joints to drive: the robot has no actuators.")
    # stand the robot on the floor: its lowest shape just touches z = 0
    first = wb.find("body")
    stand = None
    if first is not None and first.find("freejoint") is not None and lowest[0] < 1e8:
        p0 = [float(x) for x in first.get("pos").split()] if first.get("pos") else [0.0, 0.0, 0.0]
        p0[2] = p0[2] - lowest[0] + 0.002
        first.set("pos", _fmt(p0))
        stand = p0[2]
    ET.indent(root)
    out = os.path.join(out_dir, "%s.xml" % name)
    with open(out, "w", encoding="utf-8") as f:
        f.write(ET.tostring(root, encoding="unicode"))
    import mujoco
    m = mujoco.MjModel.from_xml_path(out)
    report = {"source": os.path.basename(str(usd_path)), "mjcf": os.path.basename(out), "bodies": int(m.nbody - 1), "joints": int(m.njnt),
              "actuators": int(m.nu), "collision_shapes": ncoll[0], "visual_shapes": nvis[0], "meshes": len(mesh_files),
              "mass_kg": round(float(sum(m.body_mass)), 2), "motors_from": motors, "floating_base": first is not None and first.find("freejoint") is not None,
              "base_height_m": round(stand, 3) if stand is not None else None, "meters_per_unit": mpu, "up_axis": "Y" if yup else "Z",
              "variants": variants, "warnings": warn, "files": [os.path.basename(out)] + mesh_files}
    say("%s → %s: %d bodies, %d joints, %d motors (%s), %d collision shapes, %d meshes, %.1f kg." % (
        report["source"], report["mjcf"], report["bodies"], report["joints"], report["actuators"],
        ", ".join("%d %s" % (v, k) for k, v in motors.items() if v) or "none", ncoll[0], len(mesh_files), report["mass_kg"]))
    for w in warn:
        say("  note: " + w)
    return out, report


def _count(bodies, b):
    return 1 + sum(_count(bodies, c) for c in bodies[b]["children"])


def dependencies(layer_path):
    """the files a USD file refers to (sublayers, references, payloads, textures), as written in it"""
    from pxr import UsdUtils
    sub, refs, pays = UsdUtils.ExtractExternalReferences(str(layer_path))
    return [p for p in list(sub) + list(refs) + list(pays) if p]
