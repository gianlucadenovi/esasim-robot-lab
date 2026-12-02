"""Robot Lab · terms added to the catalog (rl_terms) for the G1 curriculum: standing quietly when asked to stand,
coming to a stop from a walk without falling, and seeing the ground of a place built of objects.

    idle_feet_down   while the robot has been asked to stand for a moment (the stopping time): 1 with every foot down
                     (no stepping on the spot); a foot counts as down on anything (the floor, a step, a ramp, an object)
    feet_phase       (replaces rl_terms') pays for stepping in time with the gait clock while the robot is asked to move,
                     and over the stopping time after a stop: a robot told to stand keeps its feet down instead of
                     stepping on the spot, yet may take the steps it needs to stop
    gait_clock       (replaces rl_terms') runs on through the stopping time after the robot is told to stand, then reads
                     0 while it stands: the walking rhythm is what the policy steps to, so with it ticking a robot went on
                     stepping on the spot when told to stand; cut at once, a robot told to stop mid-stride planted both
                     feet at once and fell (the directions test: 16 falls of 16)
    stand_still      (replaces rl_terms') the cost of joints away from the standing pose only once the stopping time is
                     over, for the same reason
    ground_under     (of rl_env's RobotEnv, in a place built of objects) the height of its fixed objects, not 0
    height_map       what the robot sees of the ground round it (from the profile's lidar), for the policy
    widen            (of rl_ppo) continuing from a policy with fewer inputs works on the GPU too

The stopping time is 1.2 s: for the first 0.8 s (about one gait cycle) the clock keeps its full swing, so a robot stopped
while stepping over a kerb, a pipe or a hurdle still lifts its trailing foot clear of it; then it fades out by 1.2 s.
"""
import rl_terms as T

HOLD_S, STOP_S = 0.8, 1.2   # the clock keeps its full swing for a stride after a stop, then fades out by 1.2 s


def _idle(e, deadband=0.1):
    return (e.cmd[:, :2].norm(dim=-1) < deadband) & (e.cmd[:, 2].abs() < deadband)


def _since_moved(e):
    """seconds since each robot was last asked to move (large for a robot that has stood since its reset)"""
    import torch
    st = e.mem.get("since_moved")
    if st is None:
        st = {"t": torch.full((e.n,), 1e3, device=e.dev), "tick": e.tick}

        def reset(idx, st=st):
            st["t"][idx] = 1e3
        e.hooks.append(reset)
        e.mem["since_moved"] = st
    if st["tick"] != e.tick:            # (once a control step, however many terms read it)
        k = e.tick - st["tick"]
        st["tick"] = e.tick
        st["t"] = torch.where(_idle(e), st["t"] + k * e.ctrl_dt, torch.zeros_like(st["t"]))
    return st["t"]


def _moving(e):
    """1 while asked to move and for a stride after a stop, then fading to 0 by the end of the stopping time; 0 standing"""
    idle = _idle(e).float()
    return (1.0 - (_since_moved(e) - HOLD_S) / (STOP_S - HOLD_S)).clamp(0.0, 1.0) * idle + (1.0 - idle)


def _standing(e, deadband=0.1):
    """asked to stand, and the stopping time is over"""
    return _idle(e, deadband) & (_since_moved(e) >= STOP_S)


def _contact_needs_any(nd, p):
    """foot contact sensors; against "any": a foot on anything (the floor, a step, a ramp, an object) counts"""
    for b in p["bodies"]:
        if p["against"] in ("any", ""):
            nd.sensor("rl_bcontact_%s_any" % b, "contact", body1=b, data="found", reduce="mindist", num="1")
        else:
            nd.sensor("rl_bcontact_%s_%s" % (b, p["against"]), "contact", body1=b, geom2=p["against"], data="found", reduce="mindist", num="1")


@T.term("reward", "idle_feet_down", "While the robot has been asked to stand for longer than the stopping time (1.2 s): 1 with every foot down, 0 otherwise (a robot asked to stand keeps its feet down instead of stepping on the spot). Use a positive weight.",
        {"bodies": ([], "", "the feet (bodies)"), "against": ("any", "", "what a foot stands on: any (the floor, steps, ramps, objects: the default) or one geom such as floor"), "deadband": (0.1, "m/s", "commands slower than this mean stand")},
        needs=_contact_needs_any)
def _r_idle_feet(e, p):
    down = e.body_contacts(p["bodies"], p["against"] or "any").all(-1)
    return (_standing(e, float(p["deadband"])) & down).float()


_phase_orig = T.CATALOG["reward"]["feet_phase"]["fn"]


def _r_phase_asked(e, p):
    return _phase_orig(e, p) * _moving(e)


T.CATALOG["reward"]["feet_phase"] = dict(T.CATALOG["reward"]["feet_phase"], fn=_r_phase_asked,
                                         doc="Steps in time with the gait clock: each foot's height follows a smooth swing (up to swing_height and down again) at its place in the cycle, exp(−Σ(h − h*)² / sigma), while the robot is asked to move; after a stop it pays in full for a stride (0.8 s), then less and less until 1.2 s, and nothing while the robot stands. Needs the gait_clock observation. Use a positive weight.")

_clock_orig = T.CATALOG["observation"]["gait_clock"]["fn"]


def _o_clock_fading(e, p):
    return _clock_orig(e, p) * _moving(e).unsqueeze(-1)


T.CATALOG["observation"]["gait_clock"] = dict(T.CATALOG["observation"]["gait_clock"], fn=_o_clock_fading,
                                              doc="The walking rhythm: cos and sin of each foot's place in the gait cycle while the robot is asked to move; after a stop it keeps its full swing for a stride (0.8 s), so the robot finishes its step (over an obstacle too), then fades to 0 by 1.2 s, and it is 0 while the robot stands. The controller's own clock, not a sensor (from: policy).")

_still_orig = T.CATALOG["reward"]["stand_still"]["fn"]


def _r_still_after_stop(e, p):
    return _still_orig(e, p) * (_since_moved(e) >= STOP_S).float()


T.CATALOG["reward"]["stand_still"] = dict(T.CATALOG["reward"]["stand_still"], fn=_r_still_after_stop,
                                          doc="When the robot has been asked to stand for longer than the stopping time (1.2 s): how far the joints are from the default pose, Σ|q − q₀|. Use a negative weight.")


# ── the ground under the robots in a place built of objects (scene.items) ────────────────────────────────────────────
# A terrain (rl_terrain) knows its heights; a place built of objects did not: the ground under any point was the floor,
# 0, so the height scan of the critic, the fall test (the base low above the ground) and the drive's ground saw no kerb,
# step or hurdle. Here the fixed objects are measured once, from above, every 5 cm (rays cast in MuJoCo on the CPU at
# the start, with the robot and the movable objects moved out of the way), and the ground under a point is read from that
# grid. Movable objects (a cone, a crate) are not in it: they do not stay where they were. Overhead parts (a doorway's
# lintel, 2.2 m up) are not the ground: where there is room to walk under them, the ground is what is under them.
import rl_env as _rl_env

GRID_RES = 0.05
OVERHEAD_M, CLEARANCE_M = 1.5, 1.2     # surfaces higher than this may be overhead; under them, this much room to walk
_gu_orig = _rl_env.RobotEnv.ground_under


def _items_grid(e):
    g = e.mem.get("items_grid")
    if g is not None:
        return g or None
    import math as _m
    import mujoco
    import numpy as np
    import torch
    items = [it for it in ((e.task.get("scene") or {}).get("items") or []) if isinstance(it, dict) and it.get("position")]
    if not items:
        e.mem["items_grid"] = False
        return None
    xs = [float(it["position"][0]) for it in items]
    ys = [float(it["position"][1]) for it in items]
    x0, y0 = min(xs) - 3.0, min(ys) - 3.0
    nx, ny = int(_m.ceil((max(xs) + 3.0 - x0) / GRID_RES)) + 1, int(_m.ceil((max(ys) + 3.0 - y0) / GRID_RES)) + 1
    m = e.m
    d = mujoco.MjData(m)
    far = 0
    for j in range(m.njnt):               # the robot and the movable objects, out of the way
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            a = int(m.jnt_qposadr[j])
            d.qpos[a:a + 3] = [1e4 + 10.0 * far, 1e4, -50.0]
            d.qpos[a + 3:a + 7] = [1.0, 0.0, 0.0, 0.0]
            far += 1
    mujoco.mj_forward(m, d)
    H = np.zeros((ny, nx), dtype=np.float32)
    top = 10.0
    down = np.array([0.0, 0.0, -1.0])
    up = np.array([0.0, 0.0, 1.0])
    gid = np.zeros(1, dtype=np.int32)
    p = np.zeros(3)
    for iy in range(ny):
        p[1] = y0 + iy * GRID_RES
        for ix in range(nx):
            p[0], p[2] = x0 + ix * GRID_RES, top
            dist = mujoco.mj_ray(m, d, p, down, None, 1, -1, gid)
            if dist < 0:
                continue
            h = top - dist
            if h > OVERHEAD_M:
                # something high: a lintel the robot walks under, or a wall? the surface under the overhead height, then
                # how much room there is above it (a wall: none, its top is the first thing above; a lintel: 2 m)
                p[2] = OVERHEAD_M
                d2 = mujoco.mj_ray(m, d, p, down, None, 1, -1, gid)
                low = max(0.0, OVERHEAD_M - d2) if d2 >= 0 else 0.0
                p[2] = low + 0.02
                d3 = mujoco.mj_ray(m, d, p, up, None, 1, -1, gid)
                if d3 >= CLEARANCE_M and p[2] + d3 < h - 0.02:
                    h = low
            H[iy, ix] = max(0.0, h)
    g = {"x0": x0, "y0": y0, "nx": nx, "ny": ny, "H": torch.tensor(H, device=e.dev)}
    e.mem["items_grid"] = g
    if getattr(e, "log", None):
        try:
            e.log("The ground of %s: its fixed objects measured every %.0f cm over %.0f × %.0f m (highest %.2f m)." % (
                e.task.get("name"), GRID_RES * 100, nx * GRID_RES, ny * GRID_RES, float(H.max())))
        except Exception:      # noqa: BLE001
            pass
    return g


def _ground_under(self, x, y):
    if self.terrain is not None:
        return _gu_orig(self, x, y)
    g = _items_grid(self)
    if g is None:
        return _gu_orig(self, x, y)
    fx = ((x - g["x0"]) / GRID_RES).clamp(0, g["nx"] - 1.001)
    fy = ((y - g["y0"]) / GRID_RES).clamp(0, g["ny"] - 1.001)
    ix, iy = fx.floor().long(), fy.floor().long()
    ax, ay = fx - ix, fy - iy
    H = g["H"]
    h = (H[iy, ix] * (1 - ax) + H[iy, ix + 1] * ax) * (1 - ay) + (H[iy + 1, ix] * (1 - ax) + H[iy + 1, ix + 1] * ax) * ay
    return h.to(x.dtype)


_rl_env.RobotEnv.ground_under = _ground_under


# ── what the robot sees of the ground: a height map from its lidar (or depth camera) ─────────────────────────────────
# The same grid round the base as height_scan, but from a sensor of the robot (the profile's lidar: its noise, its
# delay), so a policy may read it: with it the robot sees the kerb, the step, the hurdle it is about to cross, instead
# of finding them with its feet. On the real robot: an elevation map built from the lidar and the robot's odometry.
_scan = T.CATALOG["observation"]["height_scan"]
T.CATALOG["observation"]["height_map"] = dict(_scan, doc="What the robot sees of the ground: its height on a grid of points round the base (from the lidar or depth camera, as an elevation map), relative to the base: base height − ground − offset, clipped. A sensor's reading (noise, delay), so the policy may read it; height_scan is the simulator's exact one.")


# ── continuing from a policy with fewer inputs, on the GPU ───────────────────────────────────────────────────────────
# rl_ppo.widen gives the new inputs zero weights, so the policy acts as before; it made the zeros on the CPU, which fails
# when the policy was loaded onto the GPU. The same, on the weights' own device.
import rl_ppo as _rl_ppo


def _widen(torch, sd, obs, priv):
    sd = dict(sd)
    for key, want in (("actor.0.weight", obs), ("critic.0.weight", priv)):
        w = sd[key]
        if w.shape[1] < want:
            sd[key] = torch.cat([w, torch.zeros(w.shape[0], want - w.shape[1], dtype=w.dtype, device=w.device)], 1)
    return sd


_rl_ppo.widen = _widen
