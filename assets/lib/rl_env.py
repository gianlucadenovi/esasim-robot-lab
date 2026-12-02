"""Robot Lab · the environment: a robot task file turned into n robots that act, sense and are scored at once.

    env = RobotEnv(task, sim, mjm, train=True, seed=1, log=print)
    env.startup(); env.reset_all()
    obs = env.observe()                      # {"policy": (n, d), "critic": (n, d')}
    rew, done, info = env.step(action)       # action (n, na) in [-clip, clip]

Everything specific to a task comes from its file through the term catalog (rl_terms); nothing here knows the robot.
"""
import math
import re

import rl_terms as T


class RobotEnv:
    def __init__(self, task, sim, mjm, train=True, seed=0, log=None, terrain=None, drive=None):
        import mujoco
        import torch
        self.task, self.sim, self.m, self.train = task, sim, mjm, train
        self.log = log or (lambda *a: None)
        self.n = sim.n
        dev = self.dev = sim.tdev
        self.g = torch.Generator(device=dev).manual_seed(int(seed))
        f = self.f = dict(device=dev, dtype=torch.float32)
        ctl = task.get("control") or {}
        self.ctrl_dt = 1.0 / float(ctl.get("rate_hz", 50))
        # the base: a free joint first makes a robot that moves about (legged, flying); otherwise it is fixed (an arm)
        self.floating = mjm.njnt > 0 and int(mjm.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
        rob = task["robot"]
        base = rob.get("base") or (mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, int(mjm.jnt_bodyid[0])) if mjm.njnt else None)
        self.base_body = mjm.body(base).id if base else 1
        # what the policy drives: the joints of the actuators (position servos by default)
        if mjm.nu == 0:
            raise ValueError("The robot has no actuators: nothing for a policy to drive.")
        jids = [int(mjm.actuator_trnid[a][0]) for a in range(mjm.nu)]
        self.na = mjm.nu
        self.jq_adr = torch.tensor([int(mjm.jnt_qposadr[j]) for j in jids], device=dev)
        self.jv_adr = torch.tensor([int(mjm.jnt_dofadr[j]) for j in jids], device=dev)
        self.joint_names = [mjm.joint(j).name for j in jids]
        lo = torch.tensor([float(mjm.jnt_range[j][0]) if mjm.jnt_limited[j] else -math.pi for j in jids], **f)
        hi = torch.tensor([float(mjm.jnt_range[j][1]) if mjm.jnt_limited[j] else math.pi for j in jids], **f)
        self.jlo, self.jhi = lo, hi
        # the default pose: a keyframe of the robot file, else its pose as written
        key = rob.get("keyframe")
        self.q0 = self.q_of_key(key) if key else torch.tensor(mjm.qpos0, **f)
        # a default pose given in the task, joint by joint (regular expressions): "default_pose": {".*_knee_joint": 0.79}
        for pat, val in (rob.get("default_pose") or {}).items():
            rx = re.compile(pat)
            hit = [i for i, nm in enumerate(self.joint_names) if rx.fullmatch(nm)]
            if not hit:
                raise ValueError("robot.default_pose: no driven joint matches %s." % pat)
            for i in hit:
                self.q0[int(self.jq_adr[i])] = float(val)
        self.default = self.q0[self.jq_adr].clone()
        if self.floating and (rob.get("start_height") in (None, "auto") and rob.get("default_pose") or rob.get("start_height") == "auto"):
            self.q0[2] = self.standing_height() + 0.01
        elif rob.get("start_height") not in (None, "auto") and self.floating:
            self.q0[2] = float(rob["start_height"])
        acts = task.get("actions") or {}
        self.act_type = acts.get("type", "joint_position")
        self.act_scale = float(acts.get("scale", 0.5))
        self.act_clip = float(acts.get("clip", 5.0))
        self.weight = float(mjm.body_subtreemass[self.base_body]) * 9.81
        # sensors by name (the robot file's, and those the terms added)
        self.sadr = {}
        for i in range(mjm.nsensor):
            a, d = int(mjm.sensor_adr[i]), int(mjm.sensor_dim[i])
            self.sadr[mjm.sensor(i).name] = slice(a, a + d)
        # the terms
        self.conds = [(name, T.CATALOG["condition"][c["term"]]["fn"], T.params_of("condition", c["term"], c.get("params")))
                      for name, c in (task.get("conditions") or {}).items()]
        self.obs_groups = {}
        for grp, items in (task.get("observations") or {}).items():
            self.obs_groups[grp] = [(o, T.CATALOG["observation"][o["term"]], T.params_of("observation", o["term"], o.get("params"))) for o in items]
        if "policy" not in self.obs_groups:
            raise ValueError("The task has no policy observations: observations.policy lists what the policy reads.")
        self.rewards = [(r, T.CATALOG["reward"][r["term"]]["fn"], T.params_of("reward", r["term"], r.get("params"))) for r in (task.get("rewards") or [])]
        terms = list(task.get("terminations") or [])
        if not any(t["term"] == "invalid_state" for t in terms):
            terms.append({"term": "invalid_state"})
        self.terms = []
        for t in terms:
            given = dict(t.get("params") or {})
            for k in ("seconds", "name", "success"):
                if k in t and k not in given:
                    given[k] = t[k]
            self.terms.append((t, T.CATALOG["termination"][t["term"]]["fn"], T.params_of("termination", t["term"], given)))
        ev = task.get("events") or {}
        self.ev_startup = [(T.CATALOG["event"][x["term"]]["fn"], T.params_of("event", x["term"], x.get("params"))) for x in ev.get("startup", [])]
        self.ev_reset = [(T.CATALOG["event"][x["term"]]["fn"], T.params_of("event", x["term"], x.get("params"))) for x in ev.get("reset", [])]
        self.ev_interval = [(T.CATALOG["event"][x["term"]]["fn"], T.params_of("event", x["term"], x.get("params"))) for x in ev.get("interval", [])] if train else []
        suc = task.get("success") or {}
        self.success_cond = suc.get("condition")
        self.success_hold = int(round(float(suc.get("hold_s", 0.5)) / self.ctrl_dt))
        self.noise_scale = float((task.get("training") or {}).get("noise_scale", 1.0)) if train else 0.0
        self.survive = bool(suc.get("survive"))
        self.ep_len = next((float(t.get("seconds") or (t.get("params") or {}).get("seconds") or 10) for t in (task.get("terminations") or []) if t.get("term") == "time_out"), 10.0)
        # the ground: a terrain of tiles (rl_terrain), or flat
        self.terrain = None
        if terrain:
            import rl_terrain
            ts, H, layout = terrain
            self.terrain = rl_terrain.Terrain(ts, H, layout, dev, sim.n, self.g)
            self.terrain.start_rows(int(ts.get("start_rows", 0)) if train else int(ts.get("eval_rows", layout["rows"] - 1)))
            if not train and ts.get("eval_rows") is None:
                self.terrain.row = torch.randint(0, layout["rows"], (sim.n,), device=dev, generator=self.g)
        # commands: what the robot is asked to do (a velocity to walk at), drawn anew now and then
        self.cmd_spec = task.get("commands") or {}
        self.cmd = torch.zeros(sim.n, 3, **f)
        self.cmd_next = torch.zeros(sim.n, dtype=torch.long, device=dev)
        # heading commands ("heading": [lo, hi] in rad, world frame): the turn rate steers each robot toward a drawn
        # direction instead of being drawn itself, so robots cross the ground rather than walk in circles (a terrain
        # curriculum moves a robot up by how far it got from where it started)
        self.cmd_heading = torch.zeros(sim.n, **f) if self.cmd_spec.get("heading") else None
        self.hooks = []            # (function of idx) run at every reset: terms that keep a state per robot
        self.mem = {}              # that state, by term
        self.tick = 0              # control steps taken (all robots)
        self.curriculum = [T.CATALOG["curriculum"][c["term"]]["fn"](self, T.params_of("curriculum", c["term"], c.get("params"))) for c in (task.get("curriculum_terms") or [])]

        # the state of each robot's attempt
        n = self.n
        z = lambda *s: torch.zeros(n, *s, **f)   # noqa: E731
        self.action, self.last_action = z(self.na), z(self.na)
        self.steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.ep_ret = z()
        self.hold = torch.zeros(n, dtype=torch.long, device=dev)
        self.t_success = torch.full((n,), -1.0, **f)
        self.counted = torch.ones(n, dtype=torch.bool, device=dev)
        self.last_jv = z(self.na)
        self.start_q = self.q0.unsqueeze(0).repeat(n, 1)
        self.terminated_now = torch.zeros(n, dtype=torch.bool, device=dev)
        self.failed_now = torch.zeros(n, dtype=torch.bool, device=dev)
        self.cond = {}
        self.bank = None
        self.obs_dims = {g: sum(int(t["size"](self, p)) for _, t, p in items) for g, items in self.obs_groups.items()}
        # motors (rl_actuator): joints whose profile names a motor are driven by torque, in the simulation
        self.drive = None
        if drive:
            import rl_actuator
            rows = [drive.get(nm) or {} for nm in self.joint_names]
            d = rl_actuator.Drive(rows, n, dev, float(mjm.opt.timestep), train, self.g)
            if d.any:
                self.drive = d
                sim.attach_drive(d, self.jq_adr, self.jv_adr)
                self.motor_names = [((r.get("motor") or {}).get("id") or "") for r in rows]
                self.motor_stats_reset()

    # ── what the physics says ─────────────────────────────────────────────────────────────────────────────────────
    def q(self):
        return self.sim.qpos.float()

    def v(self):
        return self.sim.qvel.float()

    def jq(self):
        return self.sim.qpos.float()[:, self.jq_adr]

    def jv(self):
        return self.sim.qvel.float()[:, self.jv_adr]

    def base_pos(self):
        return self.q()[:, 0:3] if self.floating else self.sim.xpos[:, self.base_body].float()

    def base_quat(self):
        return self.q()[:, 3:7] if self.floating else self.sim.xquat[:, self.base_body].float()

    def base_zaxis(self):
        return T.quat_zaxis(self.base_quat())

    def projected_gravity(self):
        import torch
        g = torch.tensor([[0.0, 0.0, -1.0]], device=self.dev).expand(self.n, 3)
        return T.quat_rotate_inv(self.base_quat(), g)

    def base_lin_vel_local(self):
        """a free joint's velocity: linear in the world, angular in the body's frame"""
        if not self.floating:
            import torch
            return torch.zeros(self.n, 3, device=self.dev)
        return T.quat_rotate_inv(self.base_quat(), self.v()[:, 0:3])

    def base_ang_vel_local(self):
        if not self.floating:
            import torch
            return torch.zeros(self.n, 3, device=self.dev)
        return self.v()[:, 3:6]

    def body_id(self, name):
        try:
            return self.m.body(name).id
        except Exception:      # noqa: BLE001
            raise ValueError("The robot has no body called %s." % name)

    def body_pos(self, name):
        return self.sim.xpos[:, self.body_id(name)].float()

    def body_zaxis(self, name):
        return T.quat_zaxis(self.sim.xquat[:, self.body_id(name)].float())

    def sensor(self, name):
        if name not in self.sadr:
            raise ValueError("The robot has no sensor called %s (its sensors: %s)." % (name, ", ".join(self.sadr)))
        return self.sim.sens[:, self.sadr[name]].float()

    def sensor_dim(self, name):
        s = self.sadr.get(name)
        if s is None:
            raise ValueError("The robot has no sensor called %s." % name)
        return s.stop - s.start

    def contacts(self, geoms, against):
        import torch
        return torch.stack([self.sensor("rl_contact_%s_%s" % (g, against))[:, 0] > 0 for g in geoms], -1)

    def standing_height(self):
        """the base's height that puts the lowest shape of the robot, in its default pose, on z = 0"""
        import itertools
        import mujoco
        import numpy as np
        m = self.m
        d = mujoco.MjData(m)
        d.qpos[:] = self.q0.cpu().numpy()
        d.qpos[2] = 0.0
        mujoco.mj_kinematics(m, d)
        low = 1e9
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) == 0 or (int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0):
                continue
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = d.geom_xmat[g].reshape(3, 3)
            for sx, sy, sz in itertools.product((-1, 1), repeat=3):
                p = d.geom_xpos[g] + R @ (c + np.array([sx, sy, sz]) * h)
                low = min(low, float(p[2]))
        return -low if low < 1e8 else float(self.q0[2])

    def new_commands(self, idx):
        """draw new commands for robots idx (and when to draw again)"""
        import torch
        c = self.cmd_spec
        if not c or idx.numel() == 0:
            return
        k = idx.numel()
        for i, key in enumerate(("lin_x", "lin_y", "ang_z")):
            lo, hi = c.get(key, [0.0, 0.0])
            self.cmd[idx, i] = self.U(k, float(lo), float(hi))
        still = float(c.get("still_share", 0.0))
        if still > 0:
            s_ = torch.rand(k, device=self.dev, generator=self.g) < still
            self.cmd[idx[s_]] = 0.0
        # tiny commands are no command: stand
        small = self.cmd[idx, :2].norm(dim=-1) < float(c.get("deadband", 0.1))
        self.cmd[idx[small], :2] = 0.0
        if self.cmd_heading is not None:
            lo, hi = c["heading"]
            self.cmd_heading[idx] = self.U(k, float(lo), float(hi))
        a, b = c.get("resample_s", [10.0, 10.0])
        self.cmd_next[idx] = self.steps[idx] + (self.U(k, float(a), float(b)) / self.ctrl_dt).long()
        self.steer()

    def steer(self):
        """heading commands: the turn rate that brings each walking robot round to its heading (standing robots: none)"""
        import torch
        if self.cmd_heading is None:
            return
        c = self.cmd_spec
        err = self.cmd_heading - T.yaw_of(self.base_quat())
        err = torch.atan2(torch.sin(err), torch.cos(err))
        lo, hi = c.get("ang_z", [-1.0, 1.0])
        w = (float(c.get("heading_gain", 0.5)) * err).clamp(float(lo), float(hi))
        self.cmd[:, 2] = torch.where(self.cmd[:, :2].norm(dim=-1) > 0, w, torch.zeros_like(w))

    def body_contacts(self, bodies, against="floor"):
        import torch
        return torch.stack([self.sensor("rl_bcontact_%s_%s" % (b, against))[:, 0] > 0 for b in bodies], -1)

    def joints_matching(self, pattern):
        """indices (among the driven joints) of the joints a regular expression names; all when empty"""
        if not pattern:
            return list(range(self.na))
        rx = re.compile(pattern)
        hit = [i for i, nm in enumerate(self.joint_names) if rx.fullmatch(nm)]
        if not hit:
            raise ValueError("No driven joint matches %s (the joints: %s)." % (pattern, ", ".join(self.joint_names)))
        return hit

    def ground_under(self, x, y):
        import torch
        return self.terrain.height_at(x, y) if self.terrain is not None else torch.zeros_like(x)

    def soft_limits(self, share):
        c, r = (self.jlo + self.jhi) / 2, self.jhi - self.jlo
        return c - 0.5 * r * share, c + 0.5 * r * share

    def q_of_key(self, name):
        import torch
        try:
            k = self.m.key(name)
        except Exception:      # noqa: BLE001
            raise ValueError("The robot file has no keyframe called %s." % name)
        return torch.tensor(k.qpos, **self.f)

    def U(self, k, a, b, *shape):
        import torch
        return a + (b - a) * torch.rand(k, *shape, device=self.dev, generator=self.g)

    def set_jq_rows(self, qpos, jq):
        qpos[:, self.jq_adr] = jq

    def ctrl_for(self, targets):
        """motor commands that aim the joints at targets (position servos: the targets themselves; motors driven by
        torque get theirs from the simulation at every physics step)"""
        return targets

    # ── motors: what they did (for people studying a robot's actuators) ────────────────────────────────────────────
    def motor_stats_reset(self):
        import torch
        z = lambda: torch.zeros(self.na, device=self.dev)   # noqa: E731
        self.mstat = {"steps": 0, "tau_peak": z(), "vel_peak": z(), "at_limit": z(), "above_cont": z(), "power": z(), "dist": torch.zeros((), device=self.dev), "t": 0.0}

    def _motor_stats(self):
        import torch
        d, st = self.drive, self.mstat
        tau, v = self.sim.tq.float()[:, :self.na], self.jv()
        lim = d.limit_now(v)
        drv = d.is_motor.bool()
        st["steps"] += 1
        st["tau_peak"] = torch.maximum(st["tau_peak"], tau.abs().max(0).values)
        st["vel_peak"] = torch.maximum(st["vel_peak"], v.abs().max(0).values)
        st["at_limit"] += ((tau.abs() >= 0.97 * lim) & (tau * v > 0) & drv).float().mean(0)
        if "cont" not in st:
            st["cont"] = torch.tensor([float((((r.get("motor") or {}).get("torque") or {}).get("continuous_nm")) or 1e9) for r in d.rows], device=self.dev)
        st["above_cont"] += (tau.abs() > st["cont"]).float().mean(0)
        st["power"] += (tau * v).clamp(min=0).mean(0)                     # mechanical power out, W (driving only)
        if self.floating:
            st["dist"] = st["dist"] + self.v()[:, 0:2].norm(dim=-1).mean() * self.ctrl_dt      # (stays on the device: no wait each step)
        st["t"] += self.ctrl_dt

    def motor_report(self, groups=None):
        """per motor (or per joint group: {name: regex}) what the motors did since the last report, then start again"""
        import re
        if self.drive is None or not self.mstat["steps"]:
            return None
        st, n = self.mstat, float(self.mstat["steps"])
        rows = []
        for i, nm in enumerate(self.joint_names):
            if not int(self.drive.is_motor[i]):
                continue
            g = next((k for k, rx in (groups or {}).items() if re.fullmatch(rx, nm)), nm)
            rows.append((g, i))
        out = {}
        for g in dict.fromkeys(r[0] for r in rows):
            ii = [i for gg, i in rows if gg == g]
            pk = float(self.drive.peak0[ii].max())
            out[g] = {"motor": self.motor_names[ii[0]], "peak_torque_nm": round(float(st["tau_peak"][ii].max()), 1), "peak_torque_pct": round(100 * float(st["tau_peak"][ii].max()) / pk, 1),
                      "peak_speed_rad_s": round(float(st["vel_peak"][ii].max()), 2), "at_limit_pct": round(100 * float(st["at_limit"][ii].mean()) / n, 2),
                      "above_continuous_pct": round(100 * float(st["above_cont"][ii].mean()) / n, 2), "power_w": round(float(st["power"][ii].sum()) / n, 1)}
        tot = sum(v["power_w"] for v in out.values())
        res = {"groups": out, "power_w": round(tot, 1)}
        dist = float(st["dist"])
        if dist > 0 and st["t"] > 0:
            speed = dist / st["t"]
            res["energy_j_per_m"] = round(tot / speed, 1) if speed > 0.05 else None
        self.motor_stats_reset()
        return res

    def forces_off(self):
        import torch
        for c in self.curriculum:
            if hasattr(c, "body"):
                self.sim.set_force(c.body, torch.zeros(self.n, 3, device=self.dev))

    # ── attempts ──────────────────────────────────────────────────────────────────────────────────────────────────
    def startup(self):
        for fn, p in self.ev_startup:
            fn(self, p)

    def reset(self, idx):
        import torch
        k = idx.numel()
        if k == 0:
            return
        for c in self.curriculum:
            if hasattr(c, "on_reset"):
                c.on_reset(idx)
        self.start_q[idx] = self.q0
        self.counted[idx] = True
        for fn, p in self.ev_reset:
            fn(self, p, idx)
        if self.terrain is not None and self.floating:
            o = self.terrain.origins(idx)
            self.start_q[idx, 0:2] += o[:, 0:2]
            self.start_q[idx, 2] += o[:, 2]
        self.new_commands(idx)
        for h in self.hooks:
            h(idx)
        self.last_jv[idx] = 0.0
        q = self.start_q[idx]
        if self.drive is not None:
            self.drive.vary(idx)
            self.drive.reset_rows(idx, q[:, self.jq_adr])
        self.sim.set_rows(idx, q, torch.zeros(k, self.m.nv, device=self.dev), self.ctrl_for(q[:, self.jq_adr]) if self.drive is None else torch.zeros(k, self.m.nu, device=self.dev))
        self.action[idx] = 0.0
        self.last_action[idx] = 0.0
        self.steps[idx] = 0
        self.ep_ret[idx] = 0.0
        self.hold[idx] = 0
        self.t_success[idx] = -1.0

    def reset_all(self):
        import torch
        self.reset(torch.arange(self.n, device=self.dev))
        self.sim.refresh()

    def _conditions(self):
        self.cond = {name: fn(self, p) for name, fn, p in self.conds}

    def observe(self):
        import torch
        self._conditions()
        out = {}
        k = self.noise_scale
        for grp, items in self.obs_groups.items():
            parts = []
            for j, (o, t, p) in enumerate(items):
                x = t["fn"](self, p).float()
                if x.dim() == 1:
                    x = x.unsqueeze(-1)
                nz = float(o.get("noise", 0.0)) * k if grp == "policy" else 0.0
                if nz > 0:
                    x = x + (2 * torch.rand(x.shape, device=self.dev, generator=self.g) - 1) * nz
                if grp == "policy" and (o.get("delay_steps") or (o.get("hold_steps") or 1) > 1):
                    x = self._sensor_timing((grp, j), x, int(o.get("delay_steps") or 0), int(o.get("hold_steps") or 1))
                if o.get("scale") is not None:
                    x = x * float(o["scale"])
                if o.get("clip") is not None:
                    x = x.clamp(-float(o["clip"]), float(o["clip"]))
                parts.append(x)
            out[grp] = torch.cat(parts, -1)
        if "critic" not in out:
            out["critic"] = out["policy"]
        return out

    def _sensor_timing(self, key, x, delay, hold):
        """what a real sensor gives: a reading refreshed every hold steps (its update rate) and seen delay steps late
        (its latency). Robots that just started are filled with their present reading."""
        import torch
        st = self.mem.get(("timing", key))
        if st is None or st["buf"].shape[1:] != x.shape:
            st = {"buf": x.unsqueeze(0).repeat(delay + 1, 1, 1).clone(), "held": x.clone(), "tick": -1}
            self.mem[("timing", key)] = st
        fresh = self.steps == 0
        if st["tick"] != self.tick:
            st["tick"] = self.tick
            due = (self.steps % hold == 0) | fresh
            st["held"] = torch.where(due.unsqueeze(-1), x, st["held"])
            st["buf"] = torch.cat([st["buf"][1:], st["held"].unsqueeze(0)], 0)
        if bool(fresh.any()):
            st["held"][fresh] = x[fresh]
            st["buf"][:, fresh] = x[fresh].unsqueeze(0)
        return st["buf"][0]

    def step(self, action):
        import torch
        sim = self.sim
        a = action.clamp(-self.act_clip, self.act_clip)
        self.action = a
        tg = self.default + a * self.act_scale
        if self.drive is not None:
            self.drive.command(tg)
        else:
            sim.ctrl.copy_(self.ctrl_for(tg).to(sim.ctrl.dtype))
        for c in self.curriculum:
            c.apply()
        for fn, p in self.ev_interval:
            fn(self, p)
        sim.step()
        self.steps += 1
        self.tick += 1
        if self.drive is not None:
            self._motor_stats()
        if self.cmd_spec:
            due = (self.steps >= self.cmd_next).nonzero(as_tuple=False).flatten()
            if due.numel():
                self.new_commands(due)
            else:
                self.steer()
        self._conditions()
        # how attempts end
        failed = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        ended_well = torch.zeros_like(failed)
        timeout = torch.zeros_like(failed)
        for t, fn, p in self.terms:
            hit = fn(self, p)
            if t["term"] == "time_out":
                timeout |= hit
            elif p.get("success"):
                ended_well |= hit
            else:
                failed |= hit
        self.failed_now = failed
        self.terminated_now = failed | ended_well
        # success: the condition held for the last hold steps
        if self.success_cond:
            ok = self.cond[self.success_cond] & ~failed
            self.hold = torch.where(ok, self.hold + 1, torch.zeros_like(self.hold))
            newly = (self.hold == self.success_hold) & (self.t_success < 0)
            self.t_success = torch.where(newly, self.steps.float() * self.ctrl_dt, self.t_success)
        # the rewards
        terms = {}
        rew = torch.zeros(self.n, device=self.dev)
        for r, fn, p in self.rewards:
            x = fn(self, p).float()
            if r.get("when"):
                x = x * self.cond[r["when"]].float()
            terms[r.get("name") or r["term"]] = x
            rew = rew + float(r.get("weight", 1.0)) * x
        rew = rew * self.ctrl_dt
        floor = (self.task.get("training") or {}).get("reward_floor")
        if floor is not None:
            rew = rew.clamp(min=float(floor))
        rew = torch.nan_to_num(rew, nan=0.0)
        self.last_action = a
        self.last_jv = self.jv().clone()
        self.ep_ret += rew
        done = failed | ended_well | timeout
        if self.survive:
            success = timeout & ~failed & ~ended_well
            if self.success_cond:
                success = success & (self.hold >= self.success_hold)
        else:
            success = (self.hold >= self.success_hold) & ~failed if self.success_cond else ended_well
        info = {"timeout": timeout & ~failed & ~ended_well, "failed": failed, "success": success, "terms": terms}
        return rew, done, info
