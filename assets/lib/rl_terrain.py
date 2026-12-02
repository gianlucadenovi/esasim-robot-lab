"""Robot Lab · terrains: a field of square tiles, harder row after row, for legged robots to learn on.

    "scene": {"terrain": {"tile": 8, "rows": 10, "cols": 16, "resolution": 0.05,
                          "kinds": {"flat": 1, "rough": 1, "slope_up": 1, "slope_down": 1, "stairs_up": 2, "stairs_down": 2, "hurdles": 1, "boxes": 1},
                          "max": {"slope": 0.4, "stairs": 0.2, "hurdles": 0.3, "boxes": 0.15, "rough": 0.05}}}

Each column is one kind of ground, each row one difficulty (the first row easy, the last the hardest the task allows).
Every tile has a flat platform in its middle, where a robot starts, and its ground rises or falls from there:
    flat          level ground
    rough         small random bumps
    slope_up      the ground rises from the platform in every direction (the robot walks up)
    slope_down    the platform is a summit (the robot walks down)
    stairs_up     steps up from the platform, in every direction
    stairs_down   the platform is the top of a stepped pyramid
    hurdles       level ground with square rings of bars round the platform, to step or jump over
    boxes         random blocks, up and down
The tiles meet at height 0, so a robot can walk from one to the next.

MuJoCo sees the field as height fields of the world body, in pieces (geoms "floor", "floor_1", ...); the same heights
on the learner's device give the height scans robots read (Terrain.height_at), and a lighter mesh of it is drawn in the
3D view (Terrain.write_ply).
"""
import math

KINDS = ("flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down", "hurdles", "boxes")
DEFAULT = {"tile": 8.0, "rows": 10, "cols": 16, "resolution": 0.05, "platform": 2.5, "border": 4.0, "seed": 1,
           "kinds": {"flat": 1.0}, "min": {}, "max": {}, "step_width": 0.31, "hurdle_width": 0.15, "hurdle_spacing": 1.2,
           "box_size": [0.4, 1.0]}
LIMITS_MIN = {"slope": 0.0, "stairs": 0.05, "hurdles": 0.05, "boxes": 0.02, "rough": 0.01}
LIMITS_MAX = {"slope": 0.4, "stairs": 0.2, "hurdles": 0.3, "boxes": 0.15, "rough": 0.05}
AMOUNT = {"rough": "rough", "slope_up": "slope", "slope_down": "slope", "stairs_up": "stairs", "stairs_down": "stairs",
          "hurdles": "hurdles", "boxes": "boxes"}


def spec(scene):
    t = (scene or {}).get("terrain")
    if not t:
        return None
    if isinstance(t, str):
        t = {"kinds": {t: 1.0}}
    s = dict(DEFAULT)
    s.update({k: v for k, v in t.items() if k not in ("min", "max")})
    s["min"] = dict(LIMITS_MIN, **(t.get("min") or {}))
    s["max"] = dict(LIMITS_MAX, **(t.get("max") or {}))
    bad = [k for k in s["kinds"] if k not in KINDS]
    if bad:
        raise ValueError("scene.terrain.kinds: no kind called %s (the kinds: %s)." % (", ".join(bad), ", ".join(KINDS)))
    return s


def columns(s):
    """the kind of each column, shared out by the kinds' weights and interleaved, so neighbouring columns differ"""
    kinds = [(k, float(w)) for k, w in s["kinds"].items() if float(w) > 0]
    tot = sum(w for _, w in kinds)
    cols = int(s["cols"])
    counts, acc, given = [], 0.0, 0
    for k, w in kinds:
        acc += w / tot * cols
        n = int(round(acc)) - given
        given += n
        counts.append((k, n))
    slots = sorted(((j + 0.5) / n, i, k) for i, (k, n) in enumerate(counts) for j in range(n))
    out = [k for _, _, k in slots]
    while len(out) < cols:
        out.append(kinds[-1][0])
    return out[:cols]


def heights(s):
    """the field's heights (numpy, rows along y, columns along x, one every resolution metres) and its layout"""
    import numpy as np
    res, tile = float(s["resolution"]), float(s["tile"])
    rows, cols = int(s["rows"]), int(s["cols"])
    border = float(s["border"])
    per = int(round(tile / res))
    nb = int(round(border / res))
    H = np.zeros((rows * per + 2 * nb + 1, cols * per + 2 * nb + 1), dtype=np.float32)
    rng = np.random.default_rng(int(s["seed"]))
    kinds = columns(s)
    half = tile / 2
    plat = float(s["platform"]) / 2
    # cell centres of one tile, from its centre
    c = (np.arange(per + 1) * res) - half
    U, V = np.meshgrid(c, c)            # U along x (columns), V along y (rows)
    D = np.maximum(np.abs(U), np.abs(V))           # square distance from the centre
    for r in range(rows):
        d = r / max(1, rows - 1)
        for ci, kind in enumerate(kinds):
            amt = AMOUNT.get(kind)
            a = (s["min"][amt] + d * (s["max"][amt] - s["min"][amt])) if amt else 0.0
            if kind == "flat":
                h = np.zeros_like(U)
            elif kind == "rough":
                blk = max(1, int(round(0.1 / res)))
                n = per // blk + 2
                noise = rng.uniform(-a, a, (n, n)).repeat(blk, 0).repeat(blk, 1)[:per + 1, :per + 1]
                h = np.where(D <= plat, 0.0, noise)
            elif kind in ("slope_up", "slope_down"):
                rise = np.clip(D - plat, 0, None) * a
                top = (half - plat) * a
                h = rise - top if kind == "slope_up" else top - rise      # 0 at the tile's edge
            elif kind in ("stairs_up", "stairs_down"):
                w = float(s["step_width"])
                nsteps = np.floor(np.clip(D - plat, 0, None) / w)
                top = math.floor((half - plat) / w) * a
                h = nsteps * a - top if kind == "stairs_up" else top - nsteps * a
                h = np.where(D >= half - 1e-6, 0.0, h)
            elif kind == "hurdles":
                hw, sp = float(s["hurdle_width"]), float(s["hurdle_spacing"])
                h = np.zeros_like(U)
                ring = plat + 0.6
                while ring + hw < half - 0.3:
                    h = np.where((D >= ring) & (D < ring + hw), a, h)
                    ring += sp
            elif kind == "boxes":
                lo, hi = s["box_size"]
                h = np.zeros_like(U)
                y = -half
                while y < half:
                    bh = rng.uniform(lo, hi)
                    x = -half
                    while x < half:
                        bw = rng.uniform(lo, hi)
                        h = np.where((U >= x) & (U < x + bw) & (V >= y) & (V < y + bh), rng.uniform(-a, a), h)
                        x += bw
                    y += bh
                h = np.where(D <= plat, 0.0, h)
            else:
                h = np.zeros_like(U)
            r0, c0 = nb + r * per, nb + ci * per
            H[r0:r0 + per + 1, c0:c0 + per + 1] = h
    layout = {"x0": -border, "y0": -border, "res": res, "tile": tile, "rows": rows, "cols": cols, "kinds": kinds,
              "nx": H.shape[1], "ny": H.shape[0], "size_x": (H.shape[1] - 1) * res, "size_y": (H.shape[0] - 1) * res}
    return H, layout


class Terrain:
    """the field on the learner's device: the robots' tiles, heights under any point, and the difficulty curriculum"""

    def __init__(self, s, H, layout, dev, n, generator=None):
        import torch
        self.s, self.L, self.dev, self.n = s, layout, dev, n
        self.H = torch.tensor(H, device=dev)
        self.kinds = layout["kinds"]
        cols = layout["cols"]
        # robot i keeps its column (its kind of ground); its row (difficulty) starts low and moves with the curriculum
        self.col = torch.arange(n, device=dev) % cols
        self.max_start = 0
        self.row = torch.zeros(n, dtype=torch.long, device=dev)
        self.g = generator

    def start_rows(self, max_row):
        import torch
        self.max_start = int(max_row)
        self.row = torch.randint(0, self.max_start + 1, (self.n,), device=self.dev, generator=self.g)

    def origins(self, idx=None):
        """the centre of each robot's tile (x, y, ground height)"""
        import torch
        row = self.row if idx is None else self.row[idx]
        col = self.col if idx is None else self.col[idx]
        t = self.L["tile"]
        x = (col.float() + 0.5) * t
        y = (row.float() + 0.5) * t
        return torch.stack([x, y, self.height_at(x, y)], -1)

    def height_at(self, x, y):
        """the ground's height under points (any shape), bilinear between the field's samples"""
        L = self.L
        fx = ((x - L["x0"]) / L["res"]).clamp(0, L["nx"] - 1.001)
        fy = ((y - L["y0"]) / L["res"]).clamp(0, L["ny"] - 1.001)
        ix, iy = fx.floor().long(), fy.floor().long()
        ax, ay = fx - ix, fy - iy
        H = self.H
        h00, h01 = H[iy, ix], H[iy, ix + 1]
        h10, h11 = H[iy + 1, ix], H[iy + 1, ix + 1]
        return (h00 * (1 - ax) + h01 * ax) * (1 - ay) + (h10 * (1 - ax) + h11 * ax) * ay

    def kind_names(self, idx):
        return [self.kinds[int(c)] for c in self.col[idx].tolist()]


CHUNK = 321      # samples a side of one height field: MuJoCo Warp's height-field contacts go wrong on large ones


def add_to_spec(spec_, s, H, layout):
    """put the field into a MuJoCo model spec as height-field geoms of the world body ("floor", "floor_1", ...: pieces of
    at most CHUNK samples a side, sharing their edge samples), replacing any plane floor"""
    import numpy as np
    import mujoco
    for g in list(spec_.worldbody.geoms):
        if g.name == "floor":
            spec_.delete(g)
    hmin, hmax = float(H.min()), float(H.max())
    res = float(layout["res"])
    ny, nx = H.shape
    step = CHUNK - 1
    k = 0
    for r0 in range(0, ny - 1, step):
        for c0 in range(0, nx - 1, step):
            P = H[r0:min(ny, r0 + CHUNK), c0:min(nx, c0 + CHUNK)]
            lo, hi = float(P.min()), float(P.max())
            span = max(1e-3, hi - lo)
            name = "floor" if k == 0 else "floor_%d" % k
            hf = spec_.add_hfield()
            hf.name = "terrain_%d" % k
            hf.nrow, hf.ncol = int(P.shape[0]), int(P.shape[1])
            sx, sy = (P.shape[1] - 1) * res, (P.shape[0] - 1) * res
            hf.size = [sx / 2, sy / 2, span, 0.5]
            hf.userdata = ((P - lo) / span).astype(np.float32).reshape(-1).tolist()
            g = spec_.worldbody.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_HFIELD
            g.hfieldname = hf.name
            g.pos = [layout["x0"] + c0 * res + sx / 2, layout["y0"] + r0 * res + sy / 2, lo]
            g.contype, g.conaffinity = 1, 1
            g.condim = 3
            g.friction = [float(s.get("friction", 1.0)), 0.005, 0.0001]
            k += 1
    return hmin, max(1e-3, hmax - hmin)


def write_ply(path, H, layout, cols=None, step=2):
    """a mesh of the field for the 3D view (binary PLY): only the columns asked for, every step-th sample; flat runs
    (floors, treads, the tops of bars) become single quads, so stairs keep their sharp edges at little weight"""
    import numpy as np
    res = layout["res"]
    per = int(round(layout["tile"] / res))
    nb = int(round((-layout["x0"]) / res))
    if cols:
        c0 = max(0, nb + min(cols) * per - nb)
        c1 = min(H.shape[1] - 1, nb + (max(cols) + 1) * per + nb)
    else:
        c0, c1 = 0, H.shape[1] - 1
    sub = H[0::step, c0:c1 + 1:step]
    ny, nx = sub.shape
    xs = layout["x0"] + (c0 + np.arange(nx) * step) * res
    ys = layout["y0"] + np.arange(ny) * step * res
    vid = lambda r, c: r * nx + c   # noqa: E731
    a, b, c_, d = sub[:-1, :-1], sub[:-1, 1:], sub[1:, :-1], sub[1:, 1:]
    flat = (np.abs(a - b) < 1e-6) & (np.abs(a - c_) < 1e-6) & (np.abs(a - d) < 1e-6)
    tris = []
    for r in range(ny - 1):
        f = flat[r]
        h = a[r]
        # quads that are not flat: two triangles each
        nf = np.nonzero(~f)[0]
        if len(nf):
            i0 = vid(r, nf)
            tris.append(np.stack([i0, i0 + 1, i0 + nx + 1], -1))
            tris.append(np.stack([i0, i0 + nx + 1, i0 + nx], -1))
        # flat runs of the same height: one quad each
        fl = np.nonzero(f)[0]
        if len(fl):
            brk = np.nonzero((np.diff(fl) != 1) | (np.abs(np.diff(h[fl])) > 1e-6))[0]
            starts = np.concatenate([[fl[0]], fl[brk + 1]])
            ends = np.concatenate([fl[brk], [fl[-1]]]) + 1
            s0, e0 = vid(r, starts), vid(r, ends)
            tris.append(np.stack([s0, e0, e0 + nx], -1))
            tris.append(np.stack([s0, e0 + nx, s0 + nx], -1))
    F = np.concatenate(tris).astype(np.int64)
    used, inv = np.unique(F.reshape(-1), return_inverse=True)
    F = inv.reshape(-1, 3).astype("<i4")
    X, Y = np.meshgrid(xs, ys)
    V = np.stack([X.reshape(-1)[used], Y.reshape(-1)[used], sub.reshape(-1)[used]], -1).astype("<f4")
    # colour: a soft checker of tiles, darker row by row (harder ground reads darker)
    tx = np.floor((V[:, 0] - 1e-4) / layout["tile"]).astype(int)
    ty = np.clip(np.floor((V[:, 1] - 1e-4) / layout["tile"]).astype(int), 0, layout["rows"] - 1)
    level = ty / max(1, layout["rows"] - 1)
    base = 196 - 70 * level - 10 * ((tx + ty) % 2)
    C = np.stack([base, base + 6, base + 14], -1).clip(0, 255).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n"
                 % (len(V), len(F))).encode())
        vd = np.zeros(len(V), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        vd["p"], vd["c"] = V, C
        f.write(vd.tobytes())
        fd = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)])
        fd["n"], fd["i"] = 3, F
        f.write(fd.tobytes())
    return {"vertices": int(len(V)), "faces": int(len(F)), "bytes": int(len(V) * 15 + len(F) * 13)}
