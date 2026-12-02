"""Robot Lab · actuators: what a motor can do, written once per motor model and named by the robot profile.

A file <id>.actuator.json (format esasim.actuator/1) describes one motor model as it sits in a joint (after its gearbox):

    {"format": "esasim.actuator/1", "id": "unitree-h1-knee", "name": "Unitree M107 (H1 knee)", "maker": "Unitree",
     "torque": {"peak_nm": 360, "continuous_nm": 120},
     "speed": {"full_torque_rad_s": 12, "no_load_rad_s": 23},     # torque falls in a line between the two
     "curve": [[0, 360], [12, 360], [23, 0]],                      # or the datasheet's points (speed rad/s, torque N·m)
     "rotor_inertia_kgm2": 0.04, "friction_nm": 1.0, "damping_nms": 0.5, "delay_ms": 2,
     "variation": {"strength_pct": 10, "kp_pct": 10, "kd_pct": 10, "delay_ms": [0, 8]},
     "source": {"kind": "assigned" | "datasheet", "note": "...", "url": "...", "document": "..."}}

The robot profile names a motor per joint group and keeps the controller's own gains:
    "actuators": [{"group": "knees", "motor": "unitree-h1-knee", "kp": 200, "kv": 5}, ...]

In the simulation such joints are driven by torque: the PD law runs at every physics step, limited by the motor's
torque-speed envelope (when the motor drives, not when it brakes), with the command seen delay_ms late; each robot's
motors differ within the variation given (training only). Values a datasheet import fills later have the same names.
"""
import json
import os

FORMAT = "esasim.actuator/1"


def load_all(files):
    """{id: model} for the actuator files among files (paths)"""
    out = {}
    for f in files or []:
        if not str(f).endswith(".actuator.json"):
            continue
        with open(f, encoding="utf-8") as fh:
            m = json.load(fh)
        mid = m.get("id") or os.path.basename(f)[:-len(".actuator.json")]
        m["id"] = mid
        m["_file"] = os.path.basename(f)
        out[mid] = m
    return out


def problems(m):
    """what is wrong with a motor model (a list of sentences; empty when it is fine)"""
    p = []
    if m.get("format") != FORMAT:
        p.append("format must be %s" % FORMAT)
    t = m.get("torque") or {}
    if not _pos(t.get("peak_nm")):
        p.append("torque.peak_nm (the most torque it gives, N·m) is missing")
    if t.get("continuous_nm") is not None and _pos(t.get("peak_nm")) and float(t["continuous_nm"]) > float(t["peak_nm"]):
        p.append("torque.continuous_nm is above torque.peak_nm")
    try:
        wk, w0 = envelope(m)
        if w0 <= wk:
            p.append("speed.no_load_rad_s must be above speed.full_torque_rad_s")
    except ValueError as e:
        p.append(str(e))
    for k in ("rotor_inertia_kgm2", "friction_nm", "damping_nms", "delay_ms"):
        if m.get(k) is not None and float(m[k]) < 0:
            p.append("%s cannot be negative" % k)
    return p


def _pos(v):
    try:
        return float(v) > 0
    except (TypeError, ValueError):
        return False


def envelope(m):
    """(speed up to which the full torque is there, speed at which no torque is left), rad/s at the joint.
    From the datasheet's curve when there is one (its points: speed, torque), else from speed.*"""
    peak = float((m.get("torque") or {}).get("peak_nm") or 0)
    cv = m.get("curve")
    if cv:
        pts = sorted((float(a), float(b)) for a, b in cv)
        wk = max([w for w, t in pts if t >= 0.98 * peak] or [0.0])
        zero = [w for w, t in pts if t <= 0.02 * peak and w > wk]
        if zero:
            w0 = min(zero)
        else:
            # beyond the last point: carry its slope on to zero torque
            (w1, t1), (w2, t2) = pts[-2], pts[-1]
            w0 = w2 + t2 * (w2 - w1) / max(1e-9, t1 - t2) if t1 > t2 else w2 * 10
        return wk, max(w0, wk + 1e-3)
    s = m.get("speed") or {}
    if s.get("no_load_rad_s") is None:
        raise ValueError("speed.no_load_rad_s (or a curve) is missing")
    w0 = float(s["no_load_rad_s"])
    wk = float(s.get("full_torque_rad_s", 0.5 * w0))
    return wk, w0


def curve_points(m, n=24):
    """the torque-speed envelope as points (for a chart): [[rad/s, N·m], ...]"""
    peak = float(m["torque"]["peak_nm"])
    wk, w0 = envelope(m)
    return [[round(w0 * 1.05 * i / (n - 1), 3), round(max_torque(peak, wk, w0, w0 * 1.05 * i / (n - 1)), 3)] for i in range(n)]


def max_torque(peak, wk, w0, w):
    w = abs(w)
    if w <= wk:
        return peak
    return max(0.0, peak * (w0 - w) / (w0 - wk))


def digest(m):
    """a short fingerprint of what a model says (a policy records the motors it was trained with)"""
    import hashlib
    keep = {k: v for k, v in m.items() if not k.startswith("_") and k not in ("name", "notes", "source")}
    return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:10]


def groups_of(task):
    """{group: joints regex} of the task's motors (from the profile's joint groups), for per-group reports"""
    out = {}
    for r in (task.get("robot") or {}).get("actuators") or []:
        if r.get("motor"):
            out[r.get("group") or r.get("joints")] = r.get("joints")
    return out


def summary(task):
    """what motors a policy was trained with: per group its motor, gains and the motor's fingerprint"""
    out = []
    for r in (task.get("robot") or {}).get("actuators") or []:
        m = r.get("motor")
        if m:
            out.append({"group": r.get("group") or r.get("joints"), "motor": m.get("id"), "name": m.get("name"), "digest": digest(m),
                        "kp": r.get("kp"), "kv": r.get("kv"), "peak_nm": (m.get("torque") or {}).get("peak_nm"), "source": (m.get("source") or {}).get("kind")})
    return out


def law(xp, q, v, target, prev, late, kp, kd, peak, wk, w0, kd0, motor):
    """THE motor law, the one every physics backend applies before each physics step (any array library: xp is
    numpy or torch). Returns the actuator controls: for a motor, its torque kp (t - q) - kd v limited by the
    torque-speed envelope when it drives (braking gets the full peak), plus kd0 v, because MuJoCo applies -kd0 v
    itself through the actuator's bias (implicitly, which keeps light links stable); a joint without a motor gets its
    target (a position servo). late: per robot, the command is still the previous one (the delay); t = prev there.

    A backend that integrates the damping explicitly instead must subtract kd0 v itself and keep its step small enough
    for kd / (inertia) (MuJoCo's implicitfast needs neither). Rows: robots; columns: actuators."""
    lt = late.reshape(-1, 1) if hasattr(late, "reshape") else late
    t = xp.where(lt, prev, target)
    tau = kp * (t - q) - kd * v
    av = abs(v)
    lim = xp.where(av <= wk, peak, xp.maximum(peak * (w0 - av) / (w0 - wk), 0.0 * peak))
    lim = xp.where(tau * v > 0, lim, peak)
    return xp.where(motor, xp.maximum(xp.minimum(tau, lim), -lim) + kd0 * v, target)


def conformance(sim_factory, mjm, drive_rows, n=8, n_sub=4, seed=0):
    """the largest difference (N·m) between a backend's motor torques and this module's law, after one control step from
    the same state: every physics backend has to pass it (rl_sim's Warp kernel, CPU MuJoCo, and those to come).
    sim_factory(mjm, n, n_sub) makes the backend to check."""
    import numpy as np
    import torch
    import mujoco
    ref = sim_factory(mjm, n, n_sub)
    g = torch.Generator().manual_seed(seed)
    jids = [int(mjm.actuator_trnid[a][0]) for a in range(mjm.nu)]
    qa = torch.tensor([int(mjm.jnt_qposadr[j]) for j in jids])
    va = torch.tensor([int(mjm.jnt_dofadr[j]) for j in jids])
    d = Drive(drive_rows, n, ref.tdev, float(mjm.opt.timestep), True, torch.Generator(device=ref.tdev).manual_seed(seed))
    d.vary(torch.arange(n, device=ref.tdev))
    ref.attach_drive(d, qa.to(ref.tdev), va.to(ref.tdev))
    q0 = torch.tensor(mjm.qpos0).repeat(n, 1)
    q0[:, qa] += 0.05 * torch.randn(n, len(jids), generator=g, dtype=q0.dtype)
    ref.set_rows(torch.arange(n, device=ref.tdev), q0.to(ref.tdev), torch.zeros(n, mjm.nv, device=ref.tdev), torch.zeros(n, mjm.nu, device=ref.tdev))
    tg = (q0[:, qa] + 0.3 * torch.randn(n, len(jids), generator=g, dtype=q0.dtype)).float().to(ref.tdev)
    d.command(tg)
    # the law, stepped by plain MuJoCo with the same state (the reference)
    exp = np.zeros((n, mjm.nu))
    dd = d
    for i in range(n):
        md = mujoco.MjData(mjm)
        md.qpos[:] = q0[i].numpy()
        mujoco.mj_forward(mjm, md)
        for k in range(n_sub):
            c = law(np, md.qpos[qa.numpy()], md.qvel[va.numpy()], dd.target[i].cpu().numpy(), dd.prev[i].cpu().numpy(), k < int(dd.delay[i]),
                    dd.kp[i].cpu().numpy(), dd.kd[i].cpu().numpy(), dd.peak[i].cpu().numpy(), dd.wk.cpu().numpy(), dd.w0.cpu().numpy(),
                    dd.kd0.cpu().numpy(), dd.is_motor.cpu().numpy().astype(bool))
            md.ctrl[:] = c
            mujoco.mj_step(mjm, md)
        exp[i] = md.actuator_force
    ref.step()
    return float(np.abs(ref.tq.float().cpu().numpy() - exp).max())


class Drive:
    """the motors of one simulation: per actuator its gains and envelope, per robot its own variation and delay.

    rows: one dict per actuator of the model (in its order): {"motor": model or None, "kp", "kv"}; actuators without a
    motor stay position servos (their target goes to MuJoCo as it is)."""

    def __init__(self, rows, n, dev, timestep, train, g):
        import torch
        f = dict(device=dev, dtype=torch.float32)
        self.n, self.nu, self.dev, self.train, self.g = n, len(rows), dev, train, g
        self.timestep = float(timestep)
        self.rows = rows
        self.is_motor = torch.tensor([1 if r.get("motor") else 0 for r in rows], device=dev, dtype=torch.int32)
        self.kp0 = torch.tensor([float(r.get("kp") or 0) for r in rows], **f)
        self.kd0 = torch.tensor([float(r.get("kv") or 0) for r in rows], **f)
        pk, wk, w0, dl = [], [], [], []
        for r in rows:
            m = r.get("motor")
            if m:
                a, b = envelope(m)
                pk.append(float(m["torque"]["peak_nm"]))
                wk.append(a)
                w0.append(b)
                dl.append(float(m.get("delay_ms") or 0))
            else:
                pk.append(1e9)
                wk.append(1e9)
                w0.append(2e9)
                dl.append(0.0)
        self.peak0 = torch.tensor(pk, **f)
        self.wk = torch.tensor(wk, **f)
        self.w0 = torch.tensor(w0, **f)
        self.delay0_ms = max(dl) if dl else 0.0
        # per robot (and per motor): what training varies
        self.kp = self.kp0.unsqueeze(0).repeat(n, 1)
        self.kd = self.kd0.unsqueeze(0).repeat(n, 1)
        self.peak = self.peak0.unsqueeze(0).repeat(n, 1)
        self.delay = torch.full((n,), int(round(self.delay0_ms / 1000.0 / self.timestep)), device=dev, dtype=torch.int32)
        self.target = torch.zeros(n, self.nu, **f)
        self.prev = torch.zeros(n, self.nu, **f)
        var = [((r.get("motor") or {}).get("variation") or {}) for r in rows]
        pct = lambda k: torch.tensor([float(v.get(k) or 0) / 100.0 for v in var], **f)   # noqa: E731
        self.v_kp, self.v_kd, self.v_str = pct("kp_pct"), pct("kd_pct"), pct("strength_pct")
        dr = [v.get("delay_ms") for v in var if v.get("delay_ms") is not None]
        self.v_delay = (min(float(d[0]) for d in dr), max(float(d[1]) for d in dr)) if dr else None

    @property
    def any(self):
        return bool(self.is_motor.any())

    def vary(self, idx):
        """new motors for robots idx (each motor its own strength and gains within the variation; training only)"""
        import torch
        if idx.numel() == 0:
            return
        k = idx.numel()
        if not self.train:
            self.kp[idx], self.kd[idx], self.peak[idx] = self.kp0, self.kd0, self.peak0
            self.delay[idx] = int(round(self.delay0_ms / 1000.0 / self.timestep))
            return
        u = lambda: 2 * torch.rand(k, self.nu, device=self.dev, generator=self.g) - 1   # noqa: E731
        self.kp[idx] = self.kp0 * (1 + self.v_kp * u())
        self.kd[idx] = self.kd0 * (1 + self.v_kd * u())
        self.peak[idx] = self.peak0 * (1 + self.v_str * u())
        if self.v_delay:
            lo, hi = self.v_delay
            ms = self.delay0_ms + lo + (hi - lo) * torch.rand(k, device=self.dev, generator=self.g)
            self.delay[idx] = (ms / 1000.0 / self.timestep).round().int()

    def command(self, targets):
        """the policy's new joint targets (one control step): the last ones become the delayed ones"""
        self.prev.copy_(self.target)
        self.target.copy_(targets)

    def reset_rows(self, idx, targets):
        self.prev[idx] = targets
        self.target[idx] = targets

    def torque(self, q, v, sub):
        """the controls for physics step sub of this control step, for a PyTorch backend (q, v: (n, nu) the driven
        joints' positions and speeds, on the drive's device): the law above, with this drive's motors"""
        import torch
        return law(torch, q, v, self.target, self.prev, sub < self.delay, self.kp, self.kd, self.peak, self.wk, self.w0, self.kd0, self.is_motor.bool())

    def limit_now(self, v):
        """what each motor could give at speed v, driving (N·m)"""
        import torch
        av = v.abs()
        return torch.where(av <= self.wk, self.peak, (self.peak * (self.w0 - av) / (self.w0 - self.wk)).clamp(min=0.0))
