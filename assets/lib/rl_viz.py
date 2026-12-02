"""Robot Lab · what the 3D scene view draws: the robot as a 3D model, the scene file, and the robots' poses.

    robot_file(mjm)           esasim.robot/1: the robot's links (its geoms as meshes) and its joints, from the MuJoCo
                              model itself, so any robot a task names can be seen with no 3D work
    scene_file(task, robot)   esasim.scene/2: the floor, the lights, the cameras, the robots (one model drawn for each
                              robot in the data) and the numbers on screen
    Poser(env, k)             the poses of k robots as one item: {"list": [{"id", "pos", "quat", "q"}]}, live on the
                              telemetry channel "robots" and in recorded frames (*.frames.json) for replays

On a flat floor the robots are set out on a grid in the view (each keeps its own place in the physics), so several can
be watched; on a terrain, or among a scenario's objects, they are shown where they are. The robots shown are ones asked
to move: one told to stand still is swapped for one that walks, so the view shows the training at work.
"""
import math
import time

GRID = 2.5          # metres between robots shown side by side


def _rpy(quat):
    """URDF roll-pitch-yaw of a MuJoCo quaternion (w, x, y, z): R = Rz(yaw) Ry(pitch) Rx(roll)"""
    w, x, y, z = [float(v) for v in quat]
    r = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    p = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [r, p, yw]


def _qrot(q, v):
    w, x, y, z = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]


def _prim(kind, size, seg=12):
    """vertices and faces of a MuJoCo primitive geom, in its own frame"""
    V, F = [], []
    if kind == "box":
        a, b, c = size[0], size[1], size[2]
        V = [[sx * a, sy * b, sz * c] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        F = [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]
        return V, F
    if kind in ("sphere", "ellipsoid", "capsule"):
        rx = size[0]
        ry = size[1] if kind == "ellipsoid" else rx
        rz = size[2] if kind == "ellipsoid" else rx
        half = size[1] if kind == "capsule" else 0.0
        rings = seg // 2 + (1 if kind == "capsule" else 0)
        for i in range(rings + 1):
            th = math.pi * min(i, seg // 2) / (seg // 2) if kind != "capsule" else math.pi * (i if i <= seg // 4 else i - 1) / (seg // 2)
            off = (half if (kind == "capsule" and i <= seg // 4) else -half if kind == "capsule" else 0.0)
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                V.append([rx * math.sin(th) * math.cos(ph), ry * math.sin(th) * math.sin(ph), rz * math.cos(th) + off])
        for i in range(rings):
            for j in range(seg):
                a, b = i * seg + j, i * seg + (j + 1) % seg
                c, d = a + seg, b + seg
                F += [a, c, b, b, c, d]
        return V, F
    if kind == "cylinder":
        r, h = size[0], size[1]
        for zz in (-h, h):
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                V.append([r * math.cos(ph), r * math.sin(ph), zz])
        V += [[0, 0, -h], [0, 0, h]]
        for j in range(seg):
            a, b = j, (j + 1) % seg
            F += [a, b, a + seg, b, b + seg, a + seg, 2 * seg, b, a, 2 * seg + 1, a + seg, b + seg]
        return V, F
    return [], []


def _geom_mesh(m, g):
    import mujoco
    T = mujoco.mjtGeom
    t = int(m.geom_type[g])
    if t == T.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        V = m.mesh_vert[a:a + n].tolist()
        F = m.mesh_face[fa:fa + fn].reshape(-1).tolist()
        if F and max(F) >= n:
            F = [i - a for i in F]
    else:
        kind = {T.mjGEOM_BOX: "box", T.mjGEOM_SPHERE: "sphere", T.mjGEOM_CAPSULE: "capsule", T.mjGEOM_CYLINDER: "cylinder",
                T.mjGEOM_ELLIPSOID: "ellipsoid"}.get(t)
        if not kind:
            return None
        V, F = _prim(kind, [float(x) for x in m.geom_size[g]])
    if len(F) > 3 * MAX_FACES:
        V, F = _simplify(V, F, MAX_FACES)
    if t == T.mjGEOM_MESH:
        # (a printed or decal material, such as a logo: crisp, nearly flat shading)
        mi = int(m.geom_matid[g])
        mname = (m.material(mi).name or "") if mi >= 0 else ""
        V, F = _creases(V, F, 12.0 if mname.startswith(("print", "decal")) else CREASE)
    pos, q = [float(x) for x in m.geom_pos[g]], [float(x) for x in m.geom_quat[g]]
    V = [[round(c, 4) for c in (lambda r: [r[0] + pos[0], r[1] + pos[1], r[2] + pos[2]])(_qrot(q, v))] for v in V]
    return V, F


MAX_FACES = 24000       # a mesh drawn in the view keeps about this many triangles (CAD meshes can have 100 000s)
CREASE = 70.0           # degrees: faces meeting at more than this keep a sharp edge; below, the surface is shaded smooth


def _simplify(V, F, target):
    """fewer triangles, the shape kept: quadric edge collapse (fast_simplification) when the worker has it, else vertex
    clustering (vertices in the same small cell merge, flattened triangles go)"""
    import numpy as np
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    try:
        import fast_simplification
        nv, nf = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=max(0.0, min(0.99, 1.0 - target / float(len(F)))))
        if len(nf):
            return np.asarray(nv, dtype=np.float64).tolist(), np.asarray(nf, dtype=np.int64).reshape(-1).tolist()
    except Exception:       # noqa: BLE001  (not installed, or a mesh it cannot take: clustering below)
        pass
    lo, hi = V.min(0), V.max(0)
    size = float(np.linalg.norm(hi - lo)) or 1.0
    cell = size / 120.0
    for _ in range(8):
        key = np.floor((V - lo) / cell).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        G = inv[F]
        ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
        G = G[ok]
        if len(G) <= target * 1.3:
            break
        cell *= 1.25
    n = int(inv.max()) + 1
    sums = np.zeros((n, 3))
    np.add.at(sums, inv, V)
    cnt = np.bincount(inv, minlength=n)[:, None]
    NV = sums / np.maximum(cnt, 1)
    used, remap = np.unique(G.reshape(-1), return_inverse=True)
    return NV[used].tolist(), remap.reshape(-1).tolist()


def _creases(V, F, angle=40.0):
    """sharp edges kept sharp: a vertex is split between the faces around it that meet at more than angle degrees, so
    the views' smooth shading (vertex normals) rounds only what is round"""
    import numpy as np
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    if not len(F):
        return V.tolist(), F.reshape(-1).tolist()
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    c = math.cos(math.radians(angle))
    corner_v = F.reshape(-1)
    corner_f = np.repeat(np.arange(len(F)), 3)
    order = np.argsort(corner_v, kind="stable")
    new_idx = np.empty(len(corner_v), dtype=np.int64)
    out_v = []
    i = 0
    while i < len(order):
        j = i
        v = corner_v[order[i]]
        while j < len(order) and corner_v[order[j]] == v:
            j += 1
        groups = []          # [normal sum, new vertex index]
        for k in order[i:j]:
            fn = n[corner_f[k]]
            for g in groups:
                gn = g[0] / max(np.linalg.norm(g[0]), 1e-12)
                if float(gn @ fn) >= c:
                    g[0] = g[0] + fn
                    new_idx[k] = g[1]
                    break
            else:
                groups.append([fn.copy(), len(out_v)])
                new_idx[k] = len(out_v)
                out_v.append(V[v])
        i = j
    return np.asarray(out_v).tolist(), new_idx.tolist()


PALETTE = [0xe9ebee, 0x3a3f47, 0xd5d9de, 0x5c8dff]


def robot_file(mjm, root=None, name=None):
    """the robot as esasim.robot/1 (metres, radians), and for each of its joints the qpos address (or None)"""
    import mujoco
    m = mjm
    if root is None:
        root = int(m.jnt_bodyid[0]) if m.njnt and int(m.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE) else \
            next((b for b in range(1, m.nbody) if int(m.body_parentid[b]) == 0 and m.body_jntnum[b] > 0), 1)
    # the geoms each body shows: meshes of the visual groups when it has them, else every geom (shapes)
    by_body = {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b == 0 or int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        by_body.setdefault(b, []).append(g)
    def link(b, i):
        gs = by_body.get(b, [])
        vis = [g for g in gs if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH) and int(m.geom_group[g]) <= 2]
        parts = []
        for g in (vis or gs):
            mesh = _geom_mesh(m, g)
            if not mesh or not mesh[1]:
                continue
            rgba = [float(x) for x in (m.mat_rgba[int(m.geom_matid[g])] if int(m.geom_matid[g]) >= 0 else m.geom_rgba[g])]   # (its material's colour first)
            col = PALETTE[i % 2] if (rgba[3] < 0.99 or (abs(rgba[0] - 0.5) < 0.01 and abs(rgba[1] - 0.5) < 0.01)) else \
                (int(rgba[0] * 255) << 16) + (int(rgba[1] * 255) << 8) + int(rgba[2] * 255)
            part = {"v": [c for v in mesh[0] for c in v], "f": mesh[1], "color": col}
            mi = int(m.geom_matid[g])
            if mi >= 0:         # the material's finish, when the model gives one (MuJoCo's metallic, roughness, emission)
                if float(m.mat_metallic[mi]) >= 0:
                    part["metalness"] = round(float(m.mat_metallic[mi]), 3)
                    part["clearcoat"] = 0.0
                if float(m.mat_roughness[mi]) >= 0:
                    part["roughness"] = round(float(m.mat_roughness[mi]), 3)
                if float(m.mat_emission[mi]) > 0:
                    part["emissive"] = col
                    part["emissive_intensity"] = round(float(m.mat_emission[mi]), 3)
            parts.append(part)
        return {"parts": parts} if parts else {}
    links = [link(root, 0)]
    joints, qadr, names = [], [], {}
    def walk(parent_b, parent_name):
        for b in range(1, m.nbody):
            if int(m.body_parentid[b]) != parent_b or b == parent_b:
                continue
            jn = int(m.body_jntnum[b])
            ja = int(m.body_jntadr[b]) if jn > 0 else -1
            jt = int(m.jnt_type[ja]) if ja >= 0 else -1
            if jt == int(mujoco.mjtJoint.mjJNT_HINGE):
                kind, nm = "revolute", m.joint(ja).name
            elif jt == int(mujoco.mjtJoint.mjJNT_SLIDE):
                kind, nm = "prismatic", m.joint(ja).name
            else:
                kind, nm = "fixed", (m.body(b).name or "body%d" % b) + "_fixed"
            nm = nm or "joint%d" % len(joints)
            j = {"name": nm, "parent": parent_name, "type": kind, "xyz": [round(float(x), 6) for x in m.body_pos[b]],
                 "rpy": [round(x, 6) for x in _rpy(m.body_quat[b])]}
            if kind != "fixed":
                j["axis"] = [round(float(x), 6) for x in m.jnt_axis[ja]]
            joints.append(j)
            qadr.append((int(m.jnt_qposadr[ja]), float(m.qpos0[int(m.jnt_qposadr[ja])])) if kind != "fixed" else None)
            links.append(link(b, len(joints)))
            names[b] = nm
            walk(b, nm)
    walk(root, "base")
    rf = {"format": "esasim.robot/1", "name": name or "robot",
          "units": "m", "angle_units": "rad", "joints": joints, "links": links}
    return rf, qadr


def view_names(task):
    """(robot model file, scene file) names for a task: unitree_g1.robot.json, g1-standup.scene.json"""
    import os
    stem = os.path.splitext(os.path.basename(task["robot"]["file"]))[0]
    return stem + ".robot.json", (task.get("name") or stem) + ".scene.json"


def terrain_name(task):
    import os
    stem = os.path.splitext(os.path.basename(task["robot"]["file"]))[0]
    return (task.get("name") or stem) + ".terrain.ply"


def scene_file(task, robot_model, k=4, title=None, terrain=None):
    """the scene the 3D scene view loads: the robots drawn for each item of @robots.list (on the terrain, when there is one)"""
    side = max(1, int(math.ceil(math.sqrt(max(1, k)))))
    c = (side - 1) * GRID / 2.0
    if terrain:
        sc = {
            "format": "esasim.scene/2", "title": title or (task.get("name") or "Robot Lab"), "units": "m", "up": "z",
            "data": {"smooth": 0.2, "delay": 0.6},
            "environment": {"sky": "day", "ground": {"type": "none"}},
            "lights": [{"type": "sun", "intensity": 3, "shadows": True}],
            "models": [{"id": "terrain", "model": terrain_name(task), "position": [0, 0, 0]},
                       {"each": "@robots.list", "id": "robot-{@item.id}", "model": robot_model,
                        "position": "@item.pos", "quat": "@item.quat", "joints": "@item.q", "angle_units": "rad"}],
            "cameras": [{"id": "follow", "type": "follow", "target": "robot-0", "offset": [-3.5, -2.5, 1.8], "lag": 0.3},
                        {"id": "overview", "type": "follow", "target": "robot-0", "offset": [-9, -11, 8], "lag": 0.6},
                        {"id": "side", "type": "orbit", "target": "robot-0", "distance": 5}],
            "start": "follow",
        }
    else:
        sc = None
    base = {
        "format": "esasim.scene/2",
        "title": title or (task.get("name") or "Robot Lab"),
        "units": "m", "up": "z",
        "data": {"smooth": 0.2, "delay": 0.6},
        "environment": {"sky": "studio", "ground": {"type": "checker", "size": 80, "tile": 0.5, "reflect": 0.3}},
        "lights": [{"type": "sun", "intensity": 3, "shadows": True}],
        "models": [{"each": "@robots.list", "id": "robot-{@item.id}", "model": robot_model,
                    "position": "@item.pos", "quat": "@item.quat", "joints": "@item.q", "angle_units": "rad"}],
        "cameras": [{"id": "overview", "type": "orbit", "position": [c + 2.5 + side, c - 3 - 1.5 * side, 1.5 + 0.8 * side], "look_at": [c, c, 0.4]},
                    {"id": "follow", "type": "follow", "target": "robot-0", "offset": [-3, -2, 1.5], "lag": 0.3},
                    {"id": "side", "type": "orbit", "target": "robot-0", "distance": 4}],
        "start": "overview",
        "overlay": [
            {"type": "text", "at": "top", "text": "{@status.text}", "visible": "@status.text"},
            {"type": "tiles", "at": "left", "visible": {"expr": "@train.iteration > 0"},
             "items": [{"label": "Score", "value": "@train.score", "unit": "%", "format": "0"},
                       {"label": "Success", "value": "@train.success_pct", "unit": "%", "format": "0"},
                       {"label": "Help", "value": "@train.assist_pct", "unit": "%", "format": "0"},
                       {"label": "Steps", "value": "@train.steps_m", "unit": "M", "format": "0.0"}]},
        ],
    }
    # the scenario's objects and lights (scene.items), as the physics has them
    extra_models, extra_lights = [], []
    for i, it in enumerate(((task.get("scene") or {}).get("items")) or []):
        if not isinstance(it, dict):
            continue
        if it.get("kind") == "prop":
            m = {"id": "prop-%d" % i, "position": list(it.get("position") or [0, 0, 0]), "rotation": list(it.get("rpy_deg") or [0, 0, 0])}
            if it.get("model"):
                import os
                name = os.path.basename(str(it["model"]))
                if name.lower().endswith(".prop.json"):       # an EsaSim object: its look is the GLB beside it (Y up)
                    m.update(model=name[:-len(".prop.json")] + ".glb", scale=1.0)
                else:
                    m.update(model=name, scale=it.get("scale", 1.0), up="z")
            else:
                m.update(shape="box", size=list(it.get("size") or [1, 1, 1]), color=it.get("color") or "#8a8f98")
            extra_models.append(m)
        elif it.get("kind") == "light":
            extra_lights.append({k: v for k, v in it.items() if k != "kind"})
    for s_ in ([sc] if sc is not None else []) + [base]:
        s_["models"] = s_["models"] + extra_models
        s_["lights"] = s_["lights"] + extra_lights
    if sc is not None:
        items = [{"label": "Score", "value": "@train.score", "unit": "%", "format": "0"},
                 {"label": "Success", "value": "@train.success_pct", "unit": "%", "format": "0"},
                 {"label": "Terrain row", "value": "@train.terrain_row", "format": "0.0"},
                 {"label": "Steps", "value": "@train.steps_m", "unit": "M", "format": "0.0"}]
        sc["overlay"] = [{"type": "text", "at": "top", "text": "{@status.text}", "visible": "@status.text"},
                         {"type": "tiles", "at": "left", "visible": {"expr": "@train.iteration > 0"}, "items": items}]
        return sc
    return base


class Poser:
    """the poses of k robots, sent live at most hz times a second, and kept as frames. On a flat floor they are set out on
    a grid; on a terrain or among the scenario's objects they are shown where they are. The robots shown are ones asked
    to move: one told to stand still (or that stops being asked to move) is swapped for one that walks."""

    POOL = 512          # the robots the ones shown are picked from

    def __init__(self, env, rf_qadr, k=4, hz=5.0, ctx=None):
        self.env, self.k, self.hz, self.ctx = env, max(0, min(int(k), env.n)), float(hz), ctx
        self.qadr = rf_qadr
        side = max(1, int(math.ceil(math.sqrt(max(1, self.k)))))
        items = (((getattr(env, "task", None) or {}).get("scene") or {}).get("items")) or []
        if getattr(env, "terrain", None) is not None or items:
            self.offset = [[0.0, 0.0] for _ in range(self.k)]          # (where they are: the ground and the objects match)
        else:
            self.offset = [[(i % side) * GRID, (i // side) * GRID] for i in range(self.k)]
        self.sel = list(range(self.k))
        self.pool = min(env.n, self.POOL)
        self.last = 0.0
        self.frames = []

    def _pick(self):
        """keep showing robots that are asked to move"""
        try:
            c = self.env.cmd[:self.pool].float().cpu()
        except Exception:      # noqa: BLE001  (a task without commands: the first k)
            return
        moving = ((c[:, :2].norm(dim=-1) > 0.25) | (c[:, 2].abs() > 0.5)).tolist()
        if not any(moving):
            return
        taken = set(self.sel)
        for i, r in enumerate(self.sel):
            if not moving[r]:
                nxt = next((j for j in range(self.pool) if moving[j] and j not in taken), None)
                if nxt is not None:
                    taken.discard(r)
                    taken.add(nxt)
                    self.sel[i] = nxt

    def item(self, labels=None):
        e = self.env
        if self.k == 0:
            return {"list": []}
        self._pick()
        sel = list(self.sel)
        q = e.sim.qpos[sel].float().cpu()
        pos = e.base_pos()[sel].float().cpu()
        quat = e.base_quat()[sel].float().cpu()
        out = []
        for i in range(self.k):
            qi = q[i].tolist()
            joints = [round(qi[a[0]] - a[1], 4) if a else 0.0 for a in self.qadr]
            p = pos[i].tolist()
            w, x, y, z = quat[i].tolist()
            it = {"id": i, "pos": [round(p[0] + self.offset[i][0], 4), round(p[1] + self.offset[i][1], 4), round(p[2], 4)],
                  "quat": [round(x, 5), round(y, 5), round(z, 5), round(w, 5)], "q": joints}
            if labels:
                it["label"] = labels[sel[i]] if len(labels) > sel[i] else labels[i]
            out.append(it)
        return {"list": out}

    def live(self, force=False, labels=None):
        """send the poses now if it is time (hz a second)"""
        if self.k == 0 or self.hz <= 0 or self.ctx is None:
            return
        now = time.time()
        if force or now - self.last >= 1.0 / self.hz:
            self.last = now
            self.ctx.telemetry("robots", self.item(labels))

    def record(self, t, extra=None, labels=None):
        f = {"t": round(float(t), 3), "robots": self.item(labels)}
        if extra:
            f.update(extra)
        self.frames.append(f)


def write_view(ctx, task, mjm, k, port="view", terrain=None):
    """the robot's 3D model and the task's scene (and its terrain's mesh), on an output port (Robot Lab · Task keeps them
    in the assets' view/). terrain: (spec, heights, layout) from rl_model.build"""
    import json
    rname, sname = view_names(task)
    rf, qadr = robot_file(mjm, name=task["robot"].get("name") or rname[:-11])
    if ctx is not None:
        with open(ctx.output(port, rname), "w", encoding="utf-8") as f:
            json.dump(rf, f, separators=(",", ":"))
        lay = None
        if terrain:
            import rl_terrain
            _, H, lay = terrain
            rl_terrain.write_ply(ctx.output(port, terrain_name(task)), H, lay, cols=list(range(min(max(1, k), lay["cols"]))))
        with open(ctx.output(port, sname), "w", encoding="utf-8") as f:
            json.dump(scene_file(task, rname, k, terrain=lay), f, indent=1)
    return rf, qadr


def status(ctx, text):
    if ctx is not None:
        ctx.telemetry("status", {"text": text})
