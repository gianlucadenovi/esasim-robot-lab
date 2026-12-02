"""Robot Lab · physics backends.

The same MuJoCo model, many robots at once, behind one small interface so the rest of Robot Lab never knows which
backend runs it:

    sim.qpos, sim.qvel, sim.ctrl, sim.sens, sim.tq   PyTorch tensors (n, ...) on sim.tdev, the learner's device
    sim.step()                                        one control step (n_sub physics steps)
    sim.set_rows(idx, qpos, qvel, ctrl)               restart robots idx from a state
    sim.refresh()                                     sensors up to date after set_rows
    sim.set_force(body, f)                            a force (n, 3) on one body of each robot until changed
    sim.kick(dv)                                      add dv (n, 2) to each robot's horizontal speed (a push)
    sim.attach_drive(drive, qa, va)                   motors (rl_actuator.Drive): before EVERY physics step a backend applies
                                                      rl_actuator.law (the one motor law; a PyTorch backend calls
                                                      drive.torque(q, v, sub)); rl_actuator.conformance checks a backend

Backends:
    WarpSim   MuJoCo Warp, all robots on an NVIDIA GPU (and AMD Instinct through Warp on ROCm), one CUDA graph a step
    CpuSim    MuJoCo (C), one simulation per robot, spread over every core (MuJoCo releases the GIL): any machine
Milestone 3 adds the PyTorch MuJoCo backend for AMD Radeon, Apple, Intel and Tenstorrent.

From the Humanoid training project's simulation code, made general (no robot- or course-specific parts).
"""
import os
import time

_KERNEL = None


def _drive_kernel():
    """the motors' law as a Warp kernel (one thread per robot and motor), run before each physics step"""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import warp as wp

    @wp.kernel
    def drive(qpos: wp.array2d(dtype=wp.float32), qvel: wp.array2d(dtype=wp.float32), ctrl: wp.array2d(dtype=wp.float32),
              tgt: wp.array2d(dtype=wp.float32), prev: wp.array2d(dtype=wp.float32), kp: wp.array2d(dtype=wp.float32),
              kd: wp.array2d(dtype=wp.float32), peak: wp.array2d(dtype=wp.float32), wk: wp.array(dtype=wp.float32),
              w0: wp.array(dtype=wp.float32), kd0: wp.array(dtype=wp.float32), motor: wp.array(dtype=wp.int32), delay: wp.array(dtype=wp.int32),
              qa: wp.array(dtype=wp.int32), va: wp.array(dtype=wp.int32), sub: int):
        w, i = wp.tid()
        if motor[i] == 0:
            ctrl[w, i] = tgt[w, i]
            return
        t = tgt[w, i]
        if sub < delay[w]:
            t = prev[w, i]
        v = qvel[w, va[i]]
        tau = kp[w, i] * (t - qpos[w, qa[i]]) - kd[w, i] * v
        lim = peak[w, i]
        av = wp.abs(v)
        if tau * v > 0.0 and av > wk[i]:
            lim = wp.max(0.0, peak[w, i] * (w0[i] - av) / (w0[i] - wk[i]))
        # MuJoCo applies -kd0 v itself (implicitly): the control is the limited torque + kd0 v
        ctrl[w, i] = wp.clamp(tau, -lim, lim) + kd0[i] * v

    _KERNEL = drive
    return drive


class WarpSim:
    """MuJoCo Warp: n worlds on the GPU"""

    name = "MuJoCo Warp"

    def __init__(self, mjm, n, n_sub, device="cuda:0", nconmax=96, njmax=480, log=None):
        import torch
        import warp as wp
        import mujoco_warp as mjw

        wp.config.quiet = True
        wp.init()
        self.wp, self.mjw, self.dev, self.torch = wp, mjw, device, torch
        self.mjm, self.n, self.n_sub = mjm, n, n_sub
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(mjm)
            try:
                self.m.opt.warn_overflow = 0
            except Exception:       # noqa: BLE001
                pass
            self.d = mjw.make_data(mjm, nworld=n, nconmax=nconmax, njmax=njmax)
        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.sens = wp.to_torch(self.d.sensordata)
        self.tq = wp.to_torch(self.d.actuator_force)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)
        self.xpos = wp.to_torch(self.d.xpos)
        self.xquat = wp.to_torch(self.d.xquat)
        self.tdev = self.qpos.device
        self._qacc = wp.to_torch(self.d.qacc_warmstart) if hasattr(self.d, "qacc_warmstart") else None
        self.graph = None
        self.cuda = str(device).startswith("cuda")
        t = time.time()
        with wp.ScopedDevice(device):
            self.mjw.forward(self.m, self.d)
            for _ in range(2):
                self.mjw.step(self.m, self.d)          # (the kernels compile here, the first time on a machine)
            wp.synchronize()
            if self.cuda:
                with wp.ScopedCapture() as cap:
                    for _ in range(n_sub):
                        self.mjw.step(self.m, self.d)
                self.graph = cap.graph
        if log:
            log("MuJoCo Warp ready on %s: %d robots (kernels built in %.0f s)." % (device, n, time.time() - t))
        if self.cuda:
            torch.cuda.synchronize()

    def attach_drive(self, drive, qa, va):
        """motors driven by torque: the kernel runs before every physics step (inside the CUDA graph)"""
        wp, torch = self.wp, self.torch
        self.drive = drive
        W = lambda t: wp.from_torch(t.contiguous())   # noqa: E731
        self._dargs = [self.d.qpos, self.d.qvel, self.d.ctrl, W(drive.target), W(drive.prev), W(drive.kp), W(drive.kd), W(drive.peak),
                       W(drive.wk), W(drive.w0), W(drive.kd0), W(drive.is_motor), W(drive.delay),
                       W(qa.to(torch.int32)), W(va.to(torch.int32))]
        self._kernel = _drive_kernel()
        if self.cuda:
            torch.cuda.synchronize()
            with wp.ScopedDevice(self.dev):
                self._substeps()                      # (compiles the kernel before the capture)
                wp.synchronize()
                with wp.ScopedCapture() as cap:
                    self._substeps()
                self.graph = cap.graph

    def _substeps(self):
        for k in range(self.n_sub):
            if getattr(self, "drive", None) is not None:
                self.wp.launch(self._kernel, dim=(self.n, self.drive.nu), inputs=self._dargs + [k])
            self.mjw.step(self.m, self.d)

    def step(self):
        wp = self.wp
        if self.cuda:
            self.torch.cuda.synchronize()        # what PyTorch wrote into the arrays first, then the physics
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            with wp.ScopedDevice(self.dev):
                self._substeps()
        if self.cuda:
            wp.synchronize_device(self.dev)

    def kick(self, dv):
        self.qvel[:, :2] += dv.to(self.qvel.dtype)

    def set_force(self, body, f):
        self.xfrc[:, body, :3] = f.to(self.xfrc.dtype)

    def set_rows(self, idx, qpos, qvel, ctrl):
        self.qpos[idx] = qpos.to(self.qpos.dtype)
        self.qvel[idx] = qvel.to(self.qvel.dtype)
        self.ctrl[idx] = ctrl.to(self.ctrl.dtype)
        if self._qacc is not None:
            self._qacc[idx] = 0.0

    def refresh(self):
        if self.cuda:
            self.torch.cuda.synchronize()
        with self.wp.ScopedDevice(self.dev):
            self.mjw.forward(self.m, self.d)
        if self.cuda:
            self.wp.synchronize_device(self.dev)

    def sync(self):
        if self.cuda:
            self.wp.synchronize()


class CpuSim:
    """MuJoCo on the CPU: one simulation per robot, the robots shared out over threads"""

    name = "MuJoCo (CPU)"

    def __init__(self, mjm, n, n_sub, threads=None, log=None):
        import mujoco
        import numpy as np
        import torch
        from concurrent.futures import ThreadPoolExecutor
        self.mj, self.np, self.torch = mujoco, np, torch
        self.mjm = self.m = mjm
        self.n, self.n_sub = n, n_sub
        self.datas = [mujoco.MjData(mjm) for _ in range(n)]
        for d in self.datas:
            mujoco.mj_forward(mjm, d)
        nt = max(1, min(n, threads or (os.cpu_count() or 2)))
        self.ex = ThreadPoolExecutor(nt)
        self.parts = [list(range(i * n // nt, (i + 1) * n // nt)) for i in range(nt)]
        z = lambda *s: np.zeros(s)   # noqa: E731
        self.qpos_np, self.qvel_np, self.ctrl_np = z(n, mjm.nq), z(n, mjm.nv), z(n, mjm.nu)
        self.sens_np, self.tq_np = z(n, mjm.nsensordata), z(n, mjm.nu)
        self.xpos_np, self.xquat_np = z(n, mjm.nbody, 3), z(n, mjm.nbody, 4)
        self.forces = {}             # body: (n, 3) forces held on it
        self.drive = None
        t = lambda *s: torch.zeros(*s)   # noqa: E731
        self.qpos, self.qvel, self.ctrl = t(n, mjm.nq), t(n, mjm.nv), t(n, mjm.nu)
        self.sens, self.tq = t(n, mjm.nsensordata), t(n, mjm.nu)
        self.xpos, self.xquat = t(n, mjm.nbody, 3), t(n, mjm.nbody, 4)
        self.tdev = torch.device("cpu")
        for i, d in enumerate(self.datas):
            self._copy(i, d)
        self._pull()
        self.nt = nt
        if log:
            log("MuJoCo on the CPU: %d robots over %d threads." % (n, nt))

    def _copy(self, i, d):
        self.qpos_np[i] = d.qpos
        self.qvel_np[i] = d.qvel
        self.sens_np[i] = d.sensordata
        self.tq_np[i] = d.actuator_force
        self.xpos_np[i] = d.xpos
        self.xquat_np[i] = d.xquat

    def attach_drive(self, drive, qa, va):
        """motors driven by torque: rl_actuator.law before every physics step"""
        global law
        from rl_actuator import law
        self.drive = drive
        self._qa, self._va = qa.cpu().numpy(), va.cpu().numpy()

    def _work(self, part):
        mj, m, D, np = self.mj, self.m, self.datas, self.np
        forces = self.forces
        dv = self._dnp
        for i in part:
            d = D[i]
            d.ctrl[:] = self.ctrl_np[i]
            for b, f in forces.items():
                d.xfrc_applied[b, :3] = f[i]
            for k in range(self.n_sub):
                if dv is not None:
                    d.ctrl[:] = law(np, d.qpos[self._qa], d.qvel[self._va], dv["target"][i], dv["prev"][i], k < dv["delay"][i], dv["kp"][i], dv["kd"][i],
                                    dv["peak"][i], dv["wk"], dv["w0"], dv["kd0"], dv["motor"])
                mj.mj_step(m, d)
            self._copy(i, d)

    def step(self):
        self.ctrl_np[:] = self.ctrl.numpy()
        dr = self.drive
        self._dnp = None if dr is None else {k: getattr(dr, k).cpu().numpy() for k in ("target", "prev", "kp", "kd", "peak", "wk", "w0", "delay", "kd0")}
        if dr is not None:
            self._dnp["motor"] = dr.is_motor.cpu().numpy().astype(bool)
        list(self.ex.map(self._work, self.parts))
        self._pull()

    def _pull(self):
        T = self.torch.from_numpy
        self.qpos.copy_(T(self.qpos_np))
        self.qvel.copy_(T(self.qvel_np))
        self.sens.copy_(T(self.sens_np))
        self.tq.copy_(T(self.tq_np))
        self.xpos.copy_(T(self.xpos_np))
        self.xquat.copy_(T(self.xquat_np))

    def set_rows(self, idx, qpos, qvel, ctrl):
        qp, qv, cu = qpos.double().cpu().numpy(), qvel.double().cpu().numpy(), ctrl.double().cpu().numpy()
        for k, i in enumerate(idx.tolist()):
            d = self.datas[i]
            self.mj.mj_resetData(self.m, d)
            d.qpos[:] = qp[k]
            d.qvel[:] = qv[k]
            d.ctrl[:] = cu[k]
            self.mj.mj_forward(self.m, d)
            self._copy(i, d)
            self.ctrl_np[i] = cu[k]
        self.ctrl[idx] = ctrl.float().cpu()
        self._pull()

    def refresh(self):
        pass

    def kick(self, dv):
        d_ = dv.double().cpu().numpy()
        for i in (abs(d_).sum(-1) > 0).nonzero()[0].tolist():
            self.datas[i].qvel[0:2] += d_[i]
            self.qvel_np[i] = self.datas[i].qvel
        self._pull()

    def set_force(self, body, f):
        self.forces[int(body)] = f.double().cpu().numpy()

    def sync(self):
        pass


def make_sim(mjm, n, n_sub, want="auto", log=None, cpu_max=512, nconmax=96, njmax=480):
    """(sim, label): the best backend this worker has for the model. want: auto, nvidia (or gpu), cpu."""
    import torch
    w = str(want or "auto").lower()
    if w in ("nvidia", "gpu", "cuda", "auto"):
        err = None
        if torch.cuda.is_available():
            try:
                sim = WarpSim(mjm, n, n_sub, "cuda:0", nconmax=nconmax, njmax=njmax, log=log)
                return sim, "%s (MuJoCo Warp)" % torch.cuda.get_device_name(0)
            except ImportError as e:
                err = "MuJoCo Warp is not installed on this worker (pip install mujoco-warp): %s" % e
            except Exception as e:      # noqa: BLE001
                err = "MuJoCo Warp could not start on the GPU: %s" % e
        else:
            err = "no NVIDIA GPU that this PyTorch can use"
        if w != "auto":
            raise RuntimeError("An NVIDIA GPU was asked for, but " + err)
        if log:
            log("Physics on the CPU: " + err + ".")
    n = min(n, cpu_max)
    return CpuSim(mjm, n, n_sub, log=log), "CPU, %d cores (MuJoCo, %d robots)" % (os.cpu_count() or 1, n)
