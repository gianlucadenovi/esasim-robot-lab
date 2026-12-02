"""Robot Lab · the term catalog.

Every piece of a task is a term from this catalog, named in the task file with its settings:

    observations   what the policy (and the critic) read            {"term": "joint_vel", "scale": 0.05, "noise": 1.5}
    rewards        weighted signals, summed every control step     {"term": "upright", "weight": 2.0, "params": {"body": "torso_link"}}
    conditions     named yes/no states other terms refer to        "standing": {"term": "body_up", "params": {...}}
    terminations   when an attempt ends                            {"term": "time_out", "seconds": 10}
    events         what happens at startup, at reset, on a clock   {"term": "random_yaw"}
    curriculum     what changes as the policy gets better          {"term": "lift_assist", "params": {...}}

A term is a function of the environment (rl_env.RobotEnv) and its params. Each is registered with its kind, a one-line
description, its params (default, unit, meaning) and, when it needs them, MuJoCo sensors added to the model. The
catalog is also what the docs and the dashboard list, so a term's doc string and params are its documentation.
"""
import math

CATALOG = {"observation": {}, "reward": {}, "condition": {}, "termination": {}, "event": {}, "curriculum": {}}


def term(kind, name, doc, params=None, needs=None, size=None):
    """register a term. params: {name: (default, unit, meaning)}; size(env, p) for observations; needs(model_need, p)."""
    def wrap(fn):
        CATALOG[kind][name] = {"fn": fn, "doc": doc, "params": params or {}, "needs": needs, "size": size}
        return fn
    return wrap


def params_of(kind, name, given):
    """the params of a term: its defaults, replaced by what the task gives; unknown ones refused"""
    t = CATALOG[kind].get(name)
    if t is None:
        raise ValueError("No %s term called %s. The %s terms: %s." % (kind, name, kind, ", ".join(sorted(CATALOG[kind]))))
    p = {k: v[0] for k, v in t["params"].items()}
    for k, v in (given or {}).items():
        if k not in t["params"]:
            raise ValueError("The %s term %s has no setting %s (its settings: %s)." % (kind, name, k, ", ".join(t["params"]) or "none"))
        p[k] = v
    return p


def describe_catalog():
    """the catalog as data: for the docs, the dashboard and agents"""
    out = {}
    for kind, terms in CATALOG.items():
        out[kind] = {n: {"doc": t["doc"], "params": {k: {"default": v[0], "unit": v[1], "meaning": v[2]} for k, v in t["params"].items()}}
                     for n, t in sorted(terms.items())}
    return out


# ── observations ───────────────────────────────────────────────────────────────────────────────────────────────────
@term("observation", "base_lin_vel", "The base's linear velocity in its own frame (m/s): what an IMU-based estimator gives.", size=lambda e, p: 3)
def _o_lin(e, p):
    return e.base_lin_vel_local()


@term("observation", "base_ang_vel", "The base's angular velocity in its own frame (rad/s): a gyroscope.", size=lambda e, p: 3)
def _o_ang(e, p):
    return e.base_ang_vel_local()


@term("observation", "projected_gravity", "Which way gravity points, in the base's frame (unit vector): its tilt.", size=lambda e, p: 3)
def _o_grav(e, p):
    return e.projected_gravity()


@term("observation", "joint_pos", "Each actuated joint's angle, relative to the default pose (rad, or m for sliders).", size=lambda e, p: e.na)
def _o_jp(e, p):
    return e.jq() - e.default


@term("observation", "joint_vel", "Each actuated joint's speed (rad/s).", size=lambda e, p: e.na)
def _o_jv(e, p):
    return e.jv()


@term("observation", "last_action", "What the policy did on the step before.", size=lambda e, p: e.na)
def _o_last(e, p):
    return e.last_action


@term("observation", "base_height", "The base's height above the floor (m). A critic input: real robots rarely know it.", size=lambda e, p: 1)
def _o_h(e, p):
    return e.base_pos()[:, 2:3]


@term("observation", "body_height", "A body's height above the floor (m).", {"body": ("", "", "the body")}, size=lambda e, p: 1)
def _o_bh(e, p):
    return e.body_pos(p["body"])[:, 2:3]


@term("observation", "body_up", "A body's up axis in the world (unit vector): how it leans.", {"body": ("", "", "the body")}, size=lambda e, p: 3)
def _o_bup(e, p):
    return e.body_zaxis(p["body"])


@term("observation", "base_lin_vel_world", "The base's linear velocity in the world (m/s). A critic input.", size=lambda e, p: 3)
def _o_linw(e, p):
    return e.v()[:, 0:3]


def _contact_needs(nd, p):
    for g in p["geoms"]:
        nd.sensor("rl_contact_%s_%s" % (g, p["against"]), "contact", geom1=g, geom2=p["against"], data="found", reduce="mindist", num="1")


@term("observation", "contacts", "Whether each of some geoms touches another (1 or 0): feet on the floor, say.",
      {"geoms": ([], "", "the geoms (MJCF names)"), "against": ("floor", "", "the geom they touch")}, needs=_contact_needs,
      size=lambda e, p: len(p["geoms"]))
def _o_contacts(e, p):
    return e.contacts(p["geoms"], p["against"]).float()


@term("observation", "sensor", "A MuJoCo sensor of the robot file, by name (its own units).", {"name": ("", "", "the sensor")},
      size=lambda e, p: e.sensor_dim(p["name"]))
def _o_sensor(e, p):
    return e.sensor(p["name"])


@term("observation", "velocity_command", "The command: forward and sideways speed (m/s) and turning rate (rad/s) asked for.", size=lambda e, p: 3)
def _o_cmd(e, p):
    return e.cmd


def _scan_points(p):
    sx, sy = p["size"]
    st = float(p["spacing"])
    nx, ny = int(round(sx / st)) + 1, int(round(sy / st)) + 1
    return nx, ny


@term("observation", "height_scan", "The ground's height on a grid of points round the base (a downward lidar), relative to the base: base height − ground − offset, clipped.",
      {"size": ([1.6, 1.0], "m", "the grid's length (forward) and width"), "spacing": (0.1, "m", "between points"),
       "offset": (0.5, "m", "subtracted from each value"), "clip": (1.0, "m", "values kept within ±this")},
      size=lambda e, p: _scan_points(p)[0] * _scan_points(p)[1])
def _o_scan(e, p):
    import torch
    nx, ny = _scan_points(p)
    key = ("scan", nx, ny, float(p["spacing"]))
    if key not in e.mem:
        xs = (torch.arange(nx, device=e.dev, dtype=torch.float32) - (nx - 1) / 2) * float(p["spacing"])
        ys = (torch.arange(ny, device=e.dev, dtype=torch.float32) - (ny - 1) / 2) * float(p["spacing"])
        X, Y = torch.meshgrid(xs, ys, indexing="ij")
        e.mem[key] = (X.reshape(-1), Y.reshape(-1))
    X, Y = e.mem[key]
    pos = e.base_pos()
    yaw = yaw_of(e.base_quat())
    c, s_ = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    wx = pos[:, 0:1] + c * X[None] - s_ * Y[None]
    wy = pos[:, 1:2] + s_ * X[None] + c * Y[None]
    g = e.ground_under(wx, wy)
    return (pos[:, 2:3] - g - float(p["offset"])).clamp(-float(p["clip"]), float(p["clip"]))


@term("observation", "actuator_force", "Each motor's torque or force (N m, N).", size=lambda e, p: e.na)
def _o_tq(e, p):
    return e.sim.tq.float()


def _body_contact_needs(nd, p):
    for b in p["bodies"]:
        nd.sensor("rl_bcontact_%s_%s" % (b, p["against"]), "contact", body1=b, geom2=p["against"], data="found", reduce="mindist", num="1")


@term("observation", "feet_contact", "Whether each of some bodies (the feet) touches the ground (1 or 0).",
      {"bodies": ([], "", "the bodies"), "against": ("floor", "", "the geom they touch")}, needs=_body_contact_needs,
      size=lambda e, p: len(p["bodies"]))
def _o_feet(e, p):
    return e.body_contacts(p["bodies"], p["against"]).float()


# ── the gait clock: a walking rhythm the policy keeps step with ─────────────────────────────────────────────────────
# Without it a legged robot often finds a gait that is not a walk (one foot leading, the other dragged after it, feet
# tapping in place): nothing in tracking a speed asks for left, right, left. With it each foot has its place in a cycle
# (a biped's two half a cycle apart), the policy reads where the cycle is, and feet_phase pays for each foot's height
# following its swing. The recipe of MuJoCo Playground's humanoid joystick tasks (Apache-2.0).
CLOCK = {"cycle_hz": ([1.25, 1.5], "Hz", "gait cycles a second: drawn in this range for each attempt in training, the middle of it in tests"),
         "offsets": ([0, 180], "°", "each foot's place in the cycle (a biped: 0, 180; a trotting quadruped: 0, 180, 180, 0)")}


def _clock(e, p):
    import torch
    st = e.mem.get("gait_clock")
    if st is None:
        off = torch.tensor([math.radians(float(o)) for o in p["offsets"]], device=e.dev)
        lo, hi = (float(x) for x in p["cycle_hz"])
        st = {"off": off, "phase": off.unsqueeze(0).repeat(e.n, 1), "dt": torch.zeros(e.n, device=e.dev), "tick": e.tick}

        def reset(idx, st=st, lo=lo, hi=hi):
            k = int(idx.numel()) if hasattr(idx, "numel") else len(idx)
            f = e.U(k, lo, hi) if e.train else torch.full((k,), 0.5 * (lo + hi), device=e.dev)
            st["dt"][idx] = 2 * math.pi * e.ctrl_dt * f
            st["phase"][idx] = st["off"]
        e.hooks.append(reset)
        e.mem["gait_clock"] = st
        reset(torch.arange(e.n, device=e.dev))
    if st["tick"] != e.tick:            # (once a control step, however many terms read it)
        k = e.tick - st["tick"]
        st["tick"] = e.tick
        st["phase"] = torch.remainder(st["phase"] + st["dt"].unsqueeze(-1) * k + math.pi, 2 * math.pi) - math.pi
    return st


@term("observation", "gait_clock", "The walking rhythm: cos and sin of each foot's place in the gait cycle. The controller's own clock, not a sensor (from: policy).",
      dict(CLOCK), size=lambda e, p: 2 * len(p["offsets"]))
def _o_clock(e, p):
    import torch
    ph = _clock(e, p)["phase"]
    return torch.cat([torch.cos(ph), torch.sin(ph)], -1)


# ── conditions: named states other terms use (a reward only while standing, success when standing) ───────────────────
@term("condition", "body_up", "A body is high and upright: standing, for a legged robot.",
      {"body": ("", "", "the body whose height counts (the base when empty)"), "min_height": (0.5, "m", "its height at least"),
       "upright_body": ("", "", "the body whose lean counts (the base when empty)"), "min_upright": (0.85, "", "its up axis' vertical part at least (1 = straight)")})
def _c_up(e, p):
    h = (e.body_pos(p["body"]) if p["body"] else e.base_pos())[:, 2]
    up = (e.body_zaxis(p["upright_body"]) if p["upright_body"] else e.base_zaxis())[:, 2]
    return (h > float(p["min_height"])) & (up > float(p["min_upright"]))


@term("condition", "body_low", "A body is below a height: fallen, for a legged robot.",
      {"body": ("", "", "the body (the base when empty)"), "max_height": (0.3, "m", "below this")})
def _c_low(e, p):
    h = (e.body_pos(p["body"]) if p["body"] else e.base_pos())[:, 2]
    return h < float(p["max_height"])


@term("condition", "tilted", "The base leans more than an angle.", {"max_deg": (60.0, "deg", "the angle from upright")})
def _c_tilt(e, p):
    return e.base_zaxis()[:, 2] < math.cos(math.radians(float(p["max_deg"])))


@term("condition", "touching", "Some geoms touch another (all of them, or any).",
      {"geoms": ([], "", "the geoms"), "against": ("floor", "", "the geom they touch"), "all": (True, "", "all of them (else any)")},
      needs=_contact_needs)
def _c_touch(e, p):
    c = e.contacts(p["geoms"], p["against"])
    return c.all(-1) if p["all"] else c.any(-1)


@term("condition", "body_contact", "Any of some bodies touches the ground (a fall, when they are the torso or the pelvis).",
      {"bodies": ([], "", "the bodies"), "against": ("floor", "", "the geom they touch")}, needs=_body_contact_needs)
def _c_bcontact(e, p):
    return e.body_contacts(p["bodies"], p["against"]).any(-1)


@term("condition", "base_low_on_ground", "The base is below a height above the ground under it (fallen, on any terrain).",
      {"min_height": (0.5, "m", "fallen below this")})
def _c_low_g(e, p):
    pos = e.base_pos()
    return (pos[:, 2] - e.ground_under(pos[:, 0], pos[:, 1])) < float(p["min_height"])


# ── rewards (each multiplied by its weight and the control step; a "when" condition switches it on and off) ─────────
@term("reward", "alive", "1 for every step the attempt goes on: staying in the game pays.")
def _r_alive(e, p):
    return (~e.terminated_now).float()


@term("reward", "height_progress", "How far a body has risen between two heights (0 to 1).",
      {"body": ("", "", "the body (the base when empty)"), "low": (0.2, "m", "0 at or below"), "high": (0.75, "m", "1 at or above")})
def _r_hprog(e, p):
    h = (e.body_pos(p["body"]) if p["body"] else e.base_pos())[:, 2]
    return ((h - float(p["low"])) / max(1e-6, float(p["high"]) - float(p["low"]))).clamp(0.0, 1.0)


@term("reward", "upright", "How upright a body is: its up axis' vertical part (0 to 1), to a power.",
      {"body": ("", "", "the body (the base when empty)"), "power": (2.0, "", "the power")})
def _r_up(e, p):
    z = (e.body_zaxis(p["body"]) if p["body"] else e.base_zaxis())[:, 2]
    return z.clamp(0.0, 1.0) ** float(p["power"])


@term("reward", "default_pose", "Closeness of the joints to the default pose: exp(−Σ(q − q₀)² / sigma).",
      {"sigma": (2.0, "rad²", "how wide")})
def _r_pose(e, p):
    import torch
    return torch.exp(-((e.jq() - e.default) ** 2).sum(-1) / float(p["sigma"]))


@term("reward", "contacts_all", "1 while all of some geoms touch another (both feet down).",
      {"geoms": ([], "", "the geoms"), "against": ("floor", "", "the geom they touch")}, needs=_contact_needs)
def _r_call(e, p):
    return e.contacts(p["geoms"], p["against"]).all(-1).float()


@term("reward", "still", "Stillness of the base: exp(−|v|² / sigma), v its velocity (m/s).", {"sigma": (0.1, "m²/s²", "how strict")})
def _r_still(e, p):
    import torch
    return torch.exp(-(e.v()[:, 0:3] ** 2).sum(-1) / float(p["sigma"]))


@term("reward", "action_rate", "How much the action changed since the last step: Σ(a − a₋₁)². Use a negative weight.")
def _r_arate(e, p):
    return ((e.action - e.last_action) ** 2).sum(-1)


@term("reward", "joint_vel_l2", "Joint speeds squared: Σq̇². Use a negative weight.")
def _r_jv(e, p):
    return (e.jv() ** 2).sum(-1)


@term("reward", "joint_limits", "How far joints go past their soft limits (rad). Use a negative weight.",
      {"soft": (0.95, "", "the share of the range that is free")})
def _r_lim(e, p):
    lo, hi = e.soft_limits(float(p["soft"]))
    q = e.jq()
    return ((lo - q).clamp(min=0) + (q - hi).clamp(min=0)).sum(-1)


@term("reward", "torques_l2", "Motor torques squared: Στ² (N² m²). Use a small negative weight.")
def _r_tq(e, p):
    return (e.sim.tq.float() ** 2).sum(-1)


@term("reward", "tilt_l2", "How much the base leans: the horizontal part of gravity in its frame, squared. Use a negative weight.")
def _r_tilt(e, p):
    return (e.projected_gravity()[:, :2] ** 2).sum(-1)


@term("reward", "track_lin_vel_xy", "How well the base follows the commanded forward and sideways speed, in its yaw frame: exp(−|v − v*|² / std²).",
      {"std": (0.5, "m/s", "how strict")})
def _r_trk(e, p):
    import torch
    v = e.base_lin_vel_local()
    err = ((e.cmd[:, :2] - v[:, :2]) ** 2).sum(-1)
    return torch.exp(-err / float(p["std"]) ** 2)


@term("reward", "track_ang_vel_z", "How well the base follows the commanded turning rate: exp(−(ω − ω*)² / std²).", {"std": (0.5, "rad/s", "how strict")})
def _r_trka(e, p):
    import torch
    w = e.base_ang_vel_local()[:, 2]
    return torch.exp(-(e.cmd[:, 2] - w) ** 2 / float(p["std"]) ** 2)


@term("reward", "lin_vel_z_l2", "The base's vertical speed squared (bouncing). Use a negative weight.")
def _r_vz(e, p):
    return e.base_lin_vel_local()[:, 2] ** 2


@term("reward", "ang_vel_xy_l2", "The base's roll and pitch rates squared (wobbling). Use a negative weight.")
def _r_wxy(e, p):
    return (e.base_ang_vel_local()[:, :2] ** 2).sum(-1)


@term("reward", "joint_acc_l2", "Joint accelerations squared: Σq̈². Use a tiny negative weight.")
def _r_acc(e, p):
    return (((e.jv() - e.last_jv) / e.ctrl_dt) ** 2).sum(-1)


@term("reward", "joint_deviation_l1", "How far some joints are from the default pose: Σ|q − q₀| (keep the arms, the hips' yaw and roll still). Use a negative weight.",
      {"joints": ("", "", "the joints (a regular expression; all when empty)")})
def _r_dev(e, p):
    import torch
    key = ("dev", p["joints"])
    if key not in e.mem:
        e.mem[key] = torch.tensor(e.joints_matching(p["joints"]), device=e.dev)
    ix = e.mem[key]
    return (e.jq()[:, ix] - e.default[ix]).abs().sum(-1)


@term("reward", "joint_limits_of", "How far some joints go past their soft limits (rad). Use a negative weight.",
      {"joints": ("", "", "the joints (a regular expression; all when empty)"), "soft": (0.95, "", "the share of the range that is free")})
def _r_limj(e, p):
    import torch
    key = ("lim", p["joints"])
    if key not in e.mem:
        e.mem[key] = torch.tensor(e.joints_matching(p["joints"]), device=e.dev)
    ix = e.mem[key]
    lo, hi = e.soft_limits(float(p["soft"]))
    q = e.jq()[:, ix]
    return ((lo[ix] - q).clamp(min=0) + (q - hi[ix]).clamp(min=0)).sum(-1)


def _feet_state(e, p):
    import torch
    key = ("feet", tuple(p["bodies"]), p["against"])
    st = e.mem.get(key)
    if st is None:
        k = len(p["bodies"])
        st = {"air": torch.zeros(e.n, k, device=e.dev), "contact_t": torch.zeros(e.n, k, device=e.dev), "step": -1,
              "last_pos": None, "first": torch.zeros(e.n, k, dtype=torch.bool, device=e.dev)}
        e.mem[key] = st

        def clear(idx, st=st):
            st["air"][idx] = 0.0
            st["contact_t"][idx] = 0.0
        e.hooks.append(clear)
    step = e.tick                 # (once per step, however many terms read it)
    if st["step"] != step:
        st["step"] = step
        c = e.body_contacts(p["bodies"], p["against"])
        landed = c & (st["air"] > 0)
        st["first"] = landed
        st["last_air"] = st["air"].clone()
        st["air"] = torch.where(c, torch.zeros_like(st["air"]), st["air"] + e.ctrl_dt)
        st["contact_t"] = torch.where(c, st["contact_t"] + e.ctrl_dt, torch.zeros_like(st["contact_t"]))
        st["c"] = c
    return st


@term("reward", "feet_air_time", "Rewards steps: each foot's time in the air when it lands, minus a threshold (biped: only while one foot is down; nothing when standing still).",
      {"bodies": ([], "", "the feet (bodies)"), "against": ("floor", "", "the ground geom"), "threshold": (0.4, "s", "air time that pays nothing"),
       "biped": (True, "", "count single support only"), "cap": (0.0, "s", "the most one landing pays (0: no cap)")}, needs=_body_contact_needs)
def _r_air(e, p):
    import torch
    st = _feet_state(e, p)
    moving = (e.cmd[:, :2].norm(dim=-1) > 0.1).float()
    if p["biped"]:
        air, ct = st["air"], st["contact_t"]
        single = (st["c"].sum(-1) == 1)
        in_mode = torch.where(st["c"], ct, air)
        r = torch.where(single[:, None], in_mode, torch.zeros_like(in_mode)).min(-1).values.clamp(max=float(p["threshold"]))
        return r * moving
    r = (st["last_air"] - float(p["threshold"])) * st["first"].float()
    if float(p.get("cap") or 0) > 0:
        r = r.clamp(max=float(p["cap"]))
    return r.sum(-1) * moving


@term("reward", "feet_clearance", "Swinging feet lifted clear of the ground: Σ over feet in the air of (height above their standing height − target)², while the robot is asked to move. Use a negative weight.",
      {"bodies": ([], "", "the feet (bodies)"), "against": ("floor", "", "the ground geom"), "target": (0.08, "m", "how high a swinging foot should rise")},
      needs=_body_contact_needs)
def _r_clear(e, p):
    import torch
    st = _feet_state(e, p)
    key = ("rest", tuple(p["bodies"]))
    rest = e.mem.get(key)
    if rest is None:
        import mujoco
        d = mujoco.MjData(e.m)
        d.qpos[:] = e.q0.cpu().numpy()
        mujoco.mj_kinematics(e.m, d)
        rest = torch.tensor([float(d.xpos[e.body_id(b)][2]) for b in p["bodies"]], device=e.dev)
        e.mem[key] = rest
    pos = torch.stack([e.body_pos(b) for b in p["bodies"]], 1)
    h = pos[..., 2] - e.ground_under(pos[..., 0], pos[..., 1]) - rest
    swing = (~st["c"]).float()
    moving = (e.cmd[:, :2].norm(dim=-1) > 0.1).float()
    return ((h - float(p["target"])) ** 2 * swing).sum(-1) * moving


def _feet_rest(e, bodies):
    """each foot's height above the floor in the default pose"""
    import torch
    key = ("rest", tuple(bodies))
    rest = e.mem.get(key)
    if rest is None:
        import mujoco
        d = mujoco.MjData(e.m)
        d.qpos[:] = e.q0.cpu().numpy()
        mujoco.mj_kinematics(e.m, d)
        rest = torch.tensor([float(d.xpos[e.body_id(b)][2]) for b in bodies], device=e.dev)
        e.mem[key] = rest
    return rest


@term("reward", "feet_phase", "Steps in time with the gait clock: each foot's height follows a smooth swing (up to swing_height and down again) at its place in the cycle, exp(−Σ(h − h*)² / sigma), while the robot is asked to move or moves. Needs the gait_clock observation. Use a positive weight.",
      dict(CLOCK, bodies=([], "", "the feet (bodies), in the order of offsets"), swing_height=(0.15, "m", "how high a swinging foot rises"),
           sigma=(0.01, "m²", "how strict")))
def _r_phase(e, p):
    import torch
    st = _clock(e, p)
    pos = torch.stack([e.body_pos(b) for b in p["bodies"]], 1)
    h = pos[..., 2] - e.ground_under(pos[..., 0], pos[..., 1]) - _feet_rest(e, p["bodies"])
    x = (st["phase"] + math.pi) / (2 * math.pi)
    H = float(p["swing_height"])

    def bez(a, b, s):
        return a + (b - a) * (s ** 3 + 3 * (s ** 2 * (1 - s)))
    want = torch.where(x <= 0.5, bez(0.0, H, 2 * x), bez(H, 0.0, 2 * x - 1))
    moving = (e.cmd.norm(dim=-1) > 0.01) | (e.base_lin_vel_local()[:, :2].norm(dim=-1) > 0.1) | (e.base_ang_vel_local()[:, 2].abs() > 0.1)
    return torch.exp(-((h - want) ** 2).sum(-1) / float(p["sigma"])) * moving.float()


@term("reward", "feet_slide", "Feet sliding while on the ground: Σ|v_foot,xy| over feet in contact. Use a negative weight.",
      {"bodies": ([], "", "the feet (bodies)"), "against": ("floor", "", "the ground geom")}, needs=_body_contact_needs)
def _r_slide(e, p):
    import torch
    st = _feet_state(e, p)
    pos = torch.stack([e.body_pos(b)[:, :2] for b in p["bodies"]], 1)
    key = ("slidepos", tuple(p["bodies"]))
    last = e.mem.get(key)
    e.mem[key] = pos.clone()
    if last is None:
        return torch.zeros(e.n, device=e.dev)
    v = (pos - last).norm(dim=-1) / e.ctrl_dt
    v = torch.where(e.steps[:, None] <= 1, torch.zeros_like(v), v)
    return (v * st["c"].float()).sum(-1)


@term("reward", "stand_still", "When the command is to stand: how far the joints are from the default pose, Σ|q − q₀|. Use a negative weight.",
      {"deadband": (0.1, "m/s", "commands slower than this mean stand")})
def _r_still_cmd(e, p):
    idle = (e.cmd[:, :2].norm(dim=-1) < float(p["deadband"])) & (e.cmd[:, 2].abs() < float(p["deadband"]))
    return (e.jq() - e.default).abs().sum(-1) * idle.float()


@term("reward", "terminated", "1 on the step an attempt ends by failing (not by time). Use a negative weight.")
def _r_term(e, p):
    return e.failed_now.float()


# ── terminations ───────────────────────────────────────────────────────────────────────────────────────────────────
@term("termination", "time_out", "The attempt's time is up (not a failure).", {"seconds": (10.0, "s", "how long an attempt lasts")})
def _t_time(e, p):
    return e.steps >= int(round(float(p["seconds"]) / e.ctrl_dt))


@term("termination", "condition", "A named condition holds (a fall, say): a failure, unless success is set.",
      {"name": ("", "", "the condition"), "success": (False, "", "the attempt ends well")})
def _t_cond(e, p):
    return e.cond[p["name"]]


@term("termination", "invalid_state", "The physics broke (not a number): always on.")
def _t_nan(e, p):
    import torch
    return torch.isnan(e.q()).any(-1) | torch.isnan(e.v()).any(-1) | (e.v().abs().amax(-1) > 1e3)


# ── events ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@term("event", "pose_bank_from_drops", "At startup: makes lying poses by dropping every robot from a height, in a random pose, holding random joint targets, and keeping where it settles.",
      {"rounds": (3, "", "drops per robot"), "height": ([1.0, 1.2], "m", "drop height range, of the base"), "joint_spread": (0.3, "", "random joint angles, as a share of each range"),
       "target_spread": (0.25, "", "random joint targets held while falling, as a share of each range"), "settle_s": (2.0, "s", "time to land and settle"),
       "keep_below": (0.45, "m", "keep the poses whose base ends below this"), "max_speed": (5.0, "", "and whose joints and base move slower than this")})
def _e_bank(e, p):
    import torch
    n, dev = e.n, e.dev
    idx = torch.arange(n, device=dev)
    keep = []
    lo, hi = e.soft_limits(0.95)
    span = hi - lo
    h0, h1 = p["height"]
    for _ in range(int(p["rounds"])):
        qpos = e.q0.unsqueeze(0).repeat(n, 1)
        qpos[:, 0:2] = e.U(n, -0.3, 0.3, 2)
        qpos[:, 2] = e.U(n, h0, h1)
        quat = torch.randn(n, 4, device=dev, generator=e.g)
        qpos[:, 3:7] = quat / quat.norm(dim=-1, keepdim=True)
        e.set_jq_rows(qpos, torch.maximum(torch.minimum(e.default + e.U(n, -1, 1, e.na) * float(p["joint_spread"]) * span, hi), lo))
        qvel = torch.zeros(n, e.m.nv, device=dev)
        qvel[:, 0:6] = e.U(n, -1.0, 1.0, 6)
        targets = torch.maximum(torch.minimum(e.default + e.U(n, -1, 1, e.na) * float(p["target_spread"]) * span, hi), lo)
        e.sim.set_rows(idx, qpos, qvel, e.ctrl_for(targets))
        e.forces_off()
        for _ in range(int(round(float(p["settle_s"]) / e.ctrl_dt))):
            e.sim.step()
        q = e.q().clone()
        ok = ~torch.isnan(q).any(-1) & (e.base_pos()[:, 2] < float(p["keep_below"])) & (e.v().abs().amax(-1) < float(p["max_speed"]))
        keep.append(q[ok])
    e.bank = torch.cat(keep)
    e.log("%d lying poses made by dropping the robot (%d rounds)." % (len(e.bank), int(p["rounds"])))


@term("event", "from_keyframe", "At reset: start from a keyframe of the robot file (its default pose when empty).",
      {"name": ("", "", "the keyframe")})
def _e_key(e, p, idx):
    import torch
    q = e.q_of_key(p["name"]) if p["name"] else e.q0
    e.start_q[idx] = q.unsqueeze(0).expand(idx.numel(), -1)


@term("event", "from_pose_bank", "At reset: start from a pose made at startup (pose_bank_from_drops); a share start from the default pose instead, and are not counted in the success rate.",
      {"default_share": (0.12, "", "the share that starts from the default pose while training")})
def _e_from_bank(e, p, idx):
    import torch
    k = idx.numel()
    if e.bank is None or not len(e.bank):
        e.start_q[idx] = e.q0
        return
    q = e.bank[torch.randint(len(e.bank), (k,), device=e.dev, generator=e.g)].clone()
    share = float(p["default_share"]) if e.train else 0.0
    std = torch.rand(k, device=e.dev, generator=e.g) < share
    q[std] = e.q0
    e.start_q[idx] = q
    e.counted[idx] = ~std


@term("event", "random_yaw", "At reset: turn the robot about the vertical by a random angle.", {"range_deg": (180.0, "deg", "± this")})
def _e_yaw(e, p, idx):
    import torch
    k = idx.numel()
    r = math.radians(float(p["range_deg"]))
    yaw = e.U(k, -r, r)
    qz = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
    e.start_q[idx, 3:7] = quat_mul(qz, e.start_q[idx, 3:7])


@term("event", "random_xy", "At reset: move the robot sideways by a random amount.", {"range": (0.5, "m", "± this, in x and y")})
def _e_xy(e, p, idx):
    r = float(p["range"])
    e.start_q[idx, 0:2] = e.start_q[idx, 0:2] + e.U(idx.numel(), -r, r, 2)


@term("event", "joint_noise", "At reset: add random offsets to the joint angles.", {"scale": (0.1, "rad", "± this")})
def _e_jnoise(e, p, idx):
    import torch
    q = e.start_q[idx]
    lo, hi = e.soft_limits(0.95)
    jq = torch.maximum(torch.minimum(q[:, e.jq_adr] + e.U(idx.numel(), -1, 1, e.na) * float(p["scale"]), hi), lo)
    q[:, e.jq_adr] = jq
    e.start_q[idx] = q


@term("event", "push", "During an attempt: shove the robot now and then (a change of its horizontal speed).",
      {"every_s": ([5.0, 10.0], "s", "time between pushes, range"), "speed": ([0.1, 1.0], "m/s", "the push, range")})
def _e_push(e, p, idx=None):
    import torch
    n = e.n
    if not hasattr(e, "_push_next"):
        e._push_next = torch.zeros(n, dtype=torch.long, device=e.dev)
    a, b = p["every_s"]
    first = e._push_next == 0
    if bool(first.any()):
        e._push_next[first] = (e.U(int(first.sum()), a, b) / e.ctrl_dt).long() + 1
    due = e.steps == e._push_next
    if bool(due.any()):
        th = e.U(n, 0.0, 2 * math.pi)
        mag = e.U(n, *p["speed"]) * due
        e.sim.kick(torch.stack([torch.cos(th) * mag, torch.sin(th) * mag], -1))
        e._push_next = torch.where(due, e.steps + (e.U(n, a, b) / e.ctrl_dt).long(), e._push_next)


# ── curriculum ─────────────────────────────────────────────────────────────────────────────────────────────────────
@term("curriculum", "lift_assist", "An upward help on a body (a share of the robot's weight) while it is low, taken away step by step as the success rate passes a mark. The score counts the help still needed against the policy.",
      {"body": ("", "", "the body pulled up"), "start": (0.8, "", "the help at first, as a share of the robot's weight"), "below_height": (0.7, "m", "the help acts while the base is below this"),
       "step": (0.05, "", "how much less each time"), "promote_at": (0.6, "", "success rate that lowers it"), "min_episodes": (300, "", "attempts counted before each change"),
       "min_iterations": (10, "", "iterations between changes")})
class LiftAssist:
    def __init__(self, e, p):
        self.e, self.p = e, p
        self.body = e.body_id(p["body"])
        self.level = float(p["start"])
        self.start = float(p["start"])
        self.last_it = 0

    def apply(self):
        import torch
        e = self.e
        low = (e.base_pos()[:, 2] < float(self.p["below_height"])).float()
        f = torch.zeros(e.n, 3, device=e.dev)
        f[:, 2] = self.level * e.weight * low
        e.sim.set_force(self.body, f)

    def update(self, it, success_rate, episodes):
        p = self.p
        if self.level > 0 and episodes >= min(int(p["min_episodes"]), max(100, self.e.n)) and it - self.last_it >= int(p["min_iterations"]) and success_rate > float(p["promote_at"]):
            self.level = max(0.0, self.level - float(p["step"])) if self.level > float(p["step"]) + 1e-6 else 0.0
            self.last_it = it
            return True
        return False

    def penalty(self):
        """the share of the score withheld while help is still given"""
        return self.level / self.start if self.start > 0 else 0.0

    def state(self):
        return {"level": self.level}

    def load(self, st):
        if st and st.get("level") is not None:
            self.level = float(st["level"])


@term("curriculum", "terrain_levels", "Robots that walk out of their tile move to a harder row; those that cover less than half of what they were asked move to an easier one; those that pass the last row start again on a random one.",
      {"start_rows": (0, "", "the hardest row robots start on (0: the first)"), "up_share": (0.5, "", "walk this share of a tile to move up"),
       "down_share": (0.5, "", "walk less than this share of the commanded distance to move down")})
class TerrainLevels:
    def __init__(self, e, p):
        if e.terrain is None:
            raise ValueError("terrain_levels needs a terrain (scene.terrain).")
        self.e, self.p = e, p
        if e.train:
            e.terrain.start_rows(int(p["start_rows"]))
        self.mean_row = 0.0

    def apply(self):
        pass

    def on_reset(self, idx):
        import torch
        e, T_ = self.e, self.e.terrain
        if not e.train or idx.numel() == 0:
            return
        started = e.steps[idx] > 0
        if not bool(started.any()):
            return
        idx = idx[started]
        o = T_.origins(idx)
        walked = (e.base_pos()[idx, :2] - o[:, :2]).norm(dim=-1)
        asked = e.cmd[idx, :2].norm(dim=-1) * e.ep_len
        up = walked > float(self.p["up_share"]) * T_.L["tile"]
        down = (walked < asked * float(self.p["down_share"])) & ~up
        row = T_.row[idx] + up.long() - down.long()
        top = T_.L["rows"]
        row = torch.where(row >= top, torch.randint(0, top, row.shape, device=e.dev, generator=e.g), row.clamp(min=0))
        T_.row[idx] = row

    def update(self, it, success_rate, episodes):
        self.mean_row = float(self.e.terrain.row.float().mean())
        return False

    def penalty(self):
        return 0.0

    def state(self):
        return {"mean_row": float(self.e.terrain.row.float().mean())}

    def load(self, st):
        pass


# ── maths ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def quat_mul(a, b):
    import torch
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_rotate_inv(q, v):
    """v (world) into the frames of the unit quaternions q (w, x, y, z)"""
    import torch
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


def yaw_of(q):
    """the heading (rad) of frames q (w, x, y, z)"""
    import torch
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_zaxis(q):
    """the up axis of frames q (w, x, y, z), in the world"""
    import torch
    w, x, y, z = q.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
