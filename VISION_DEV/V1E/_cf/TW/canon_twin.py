#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TW (W1): twin-simulation observation canonicalization.
"""Shadow-environment canonicalization for a frozen VLA.

At a query step the real simulator state is copied into a SHADOW env built from the same bddl.
In the shadow copy the target object and the arm are translated by -d (xy only):
  * object: its free-joint xy qpos minus d,
  * arm: damped-least-squares IK puts the grip site at (real grip site - d) with the real
    orientation; fingers keep the real joint values (they come with the state copy).
Nothing is stepped in the shadow env; it is only forwarded and rendered.  The VLA reads the shadow
observation and its delta action is executed unchanged in the REAL env.

d(t) = d0 * f(t):  f = 1 until the object is lifted (ground truth: object z > z0 + LIFT_M at a query),
then  C0: f = 0;  C1: f = max(0, 1 - k / RAMP_Q)  (k = queries since lift).
Modes  IMG+PROP (C0/C1), IMG only (C2), PROP only (C3), EQ (shadow path with d forced to 0).
"""
import numpy as np
import mujoco

LIFT_M = 0.03
RAMP_Q = 4
VARIANTS = {
    # name: (handoff, use_img, use_prop, force_zero)
    "C0": ("hard", True, True, False),
    "C1": ("ramp", True, True, False),
    "C2": ("ramp", True, False, False),
    "C3": ("ramp", False, True, False),
    "EQ": ("ramp", True, True, True),
    "C1A": ("ramp", True, True, False),   # C1 + post-lift carry assist (TAPER-style bounded pull to basket)
    "C0A": ("hard", True, True, False),
}
VARIANTS["C1AS"] = ("ramp", True, True, False)   # C1A, arm moved by translating the robot base (no IK)
VARIANTS["C1AU"] = ("ramp", True, True, False)   # C1A, IK unless its first-query residual > 5 mm, then base shift
VARIANTS["C1U"] = ("ramp", True, True, False)    # C1, auto kinematics (no assist)
VARIANTS["C0AU"] = ("hard", True, True, False)   # C0A, auto kinematics
VARIANTS["C2U"] = ("ramp", True, False, False)   # images only, auto kinematics (no assist)
VARIANTS["C3U"] = ("ramp", False, True, False)   # proprio only, auto kinematics (no assist)
VARIANTS["P1AS"] = ("ramp", True, True, False)   # progressive arm offset, C1-style handoff, assist, base kin
VARIANTS["P0AS"] = ("hard", True, True, False)   # progressive arm offset, C0-style handoff, assist, base kin
PROGRESSIVE = {"P1AS", "P0AS"}
# Hidden injection: the executed action gets an extra xy translation (<= INJ_RATE_M per step) until it sums to d,
# and the same accumulated translation s is subtracted from the arm in the observation, so the VLA sees exactly the
# arm motion it commanded in a nominal scene while the real arm is carried to the real object.
VARIANTS["H1AU"] = ("ramp", True, True, False)
VARIANTS["H0AU"] = ("hard", True, True, False)
VARIANTS["H1AS"] = ("ramp", True, True, False)
INJECT = {"H1AU", "H0AU", "H1AS", "HHU", "HHS"}
# HH: hidden both ways.  After the lift the accumulated s is returned the same hidden way (action -= step,
# s -= step, arm AND held object shown at real - s), so the VLA never sees a jump; no carry assist.
VARIANTS["HHU"] = ("hidden", True, True, False)
VARIANTS["HHS"] = ("hidden", True, True, False)
HIDDEN_BACK = {"HHU", "HHS"}
INJ_RATE_M = 0.01
RAMP_IN_Q = 5
ASSIST = {"C1A", "C0A", "C1AS", "C1AU", "C0AU", "P1AS", "P0AS", "H1AU", "H0AU", "H1AS"}
KIN = {"HHU": "auto", "HHS": "base", "H1AU": "auto", "H0AU": "auto", "H1AS": "base", "P1AS": "base", "P0AS": "base", "C1AS": "base", "C1AU": "auto", "C1U": "auto", "C0AU": "auto", "C2U": "auto", "C3U": "auto"}  # default "ik"
AUTO_TOL_M = 0.005
# Full canonicalization arms (FullCanon).  HFU: every quantity from the simulator (upper bound).
# HFT: true d / db, but the lift is detected from proprioception only and the held object is drawn rigidly attached
# to the shadow gripper (no object pose read).  HFE: like HFT with d / db from the V1E camera locator (no truth).
FULL_MODES = {"HFU": ("truth", "truth", "truth"), "HFT": ("truth", "proprio", "rigid"),
              "HFE": ("v1e", "proprio", "rigid"),
              # grip: the held object follows the shadow gripper's full pose (position AND rotation) from the grip
              # moment = the lowest hand position while the gripper is commanded closed (not the closing onset);
              # cd: target identified by CLIP + DINOv2 template margins (tw_ident.py) instead of CLIP alone
              "HFT2": ("truth", "proprio", "grip"), "HFE2": ("cd", "proprio", "grip"),
              # gripr = grip + let go: gripper opened while held -> the object is drawn where it was let go (falls
              # straight down), no new steering; fingers closed on nothing (gap < GAP_MIN_M for DROP_MIN_STEPS) while
              # held -> dropped: the object is located once more (camera in HFE3, simulator in HFT3; fallback: below
              # the hand), drawn at its canonical pose again and the hidden steering re-targets d = new - canonical
              "HFT3": ("truth", "proprio", "gripr"), "HFE3": ("cd", "proprio", "gripr"),
              # phys: the grasp state is read from the PHYSICAL fingers, never from the gripper command (a VLA's
              # binarized gripper command can flicker step to step; the fingers do not follow a 1-3 step flicker).
              # grasp = fingers stopped (|step change| < GAP_STILL_M for DROP_MIN_STEPS steps) partly closed
              # (GAP_MIN_M < gap < open gap - GAP_SHUT_M); from that moment the object is drawn attached to the
              # shadow hand.  lift (steering re-targets the basket) = hand rise of LIFT_M above the
              # lowest hand point since the grasp.  let go = fingers re-opened > GAP_REL_M wider than at the grasp
              # for DROP_MIN_STEPS steps; drop = gap < GAP_MIN_M for DROP_MIN_STEPS steps (as gripr).
              "HFT4": ("truth", "phys", "gripr"), "HFE4": ("cd", "phys", "gripr"),
              # 5: as 4 / HFU, the shadow arm IK warm-started from the REAL joint angles every step (QWARM)
              "HFU5": ("truth", "truth", "truth"), "HFE5": ("cd", "phys", "gripr"),
              # 6: posture transfer: real joints + [model(p - s) - model(p)] (QWARM "xfer")
              "HFU6": ("truth", "truth", "truth"), "HFE6": ("cd", "phys", "gripr")}
DROP_MIN_STEPS = 2     # (position source, lift detector, held-object render)
GAP_STILL_M = 0.0005
GAP_SHUT_M = 0.010
GAP_REL_M = 0.005
NO_DROP = False            # set True only by the AB7D ablation (through _with_par)
GAP_MIN_M = 0.010          # finger gap above which a closed gripper holds something (empty closure: 4 mm)
CLOSE_MIN_STEPS = 5
_TABLES = {}


def owl_compat():
    """transformers 4.40 (OFT env) names the OWLv2 post-processing post_process_object_detection; V1E calls the
    4.53 name.  Same computation for square images (no padding offset)."""
    from transformers import Owlv2Processor
    if not hasattr(Owlv2Processor, "post_process_grounded_object_detection"):
        def _pp(self, outputs, threshold=0.1, target_sizes=None, **kw):
            return self.post_process_object_detection(outputs=outputs, threshold=threshold, target_sizes=target_sizes)
        Owlv2Processor.post_process_grounded_object_detection = _pp


def v1e_unit_depth(VV):
    """V1E multiplies the depth by a per-task factor (V1C_EXTENT.json) calibrated for the LIBERO-PRO runtime used by
    the pi0.5 runner.  The OFT environment (J2 LIBERO) renders metric depth directly: there the factor must be 1."""
    VV.Locator._fmult = lambda self, rec: 1.0


def canon_ref(task, init, root=None):
    """Precomputed canonical (base-tier) scene for (task, init): see tw_canon_table.py."""
    from pathlib import Path
    root = Path(root or Path(__file__).resolve().parent)
    if "tab" not in _TABLES:
        z = np.load(str(root / "out/TW_CANON_TABLE.npz"))
        _TABLES["tab"] = {k: z[k] for k in z.files}
    T = _TABLES["tab"]
    k = "%d|%d|" % (task, init)
    return dict(nom_q={n[len(k) + 6:]: v for n, v in T.items() if n.startswith(k + "nom_q:")},
                q_c0=T[k + "q_c0"], p_c0=T[k + "p_c0"], obj=T[k + "obj"], basket=T[k + "basket"])


def canon_est_ref(task, init, root=None, rule="v1e"):
    """V1E estimate of the target object / basket xy in the canonical scene (tw_loc_bench.py base run).
    rule "cd": the target object from the CLIP + DINOv2 identification (tw_loc_assign.py "both"), basket unchanged."""
    import json as _json
    from pathlib import Path
    root = Path(root or Path(__file__).resolve().parent)
    if "est" not in _TABLES:
        d = {}
        for f in ("out/TW_LOC_base.jsonl", "out/TW_LOC_base_test.jsonl",       # dev inits 20-24, test 40-49,
                      "out/TW_LOC_base_train.jsonl",                           # FT-recording inits 0-19
                      "out/TW_LOC_base_reserved.jsonl"):                       # reserved inits 30-39
            if (root / f).exists():
                for l in open(root / f):
                    r = _json.loads(l)
                    d[(r["task"], r["init"])] = r
        _TABLES["est"] = d
    r = _TABLES["est"].get((task, init))
    if r is None or r.get("est_obj") is None or r.get("est_basket") is None:
        return None
    out = dict(obj_xy=np.asarray(r["est_obj"][:2]), basket_xy=np.asarray(r["est_basket"][:2]))
    if rule == "cd":
        if "est_cd" not in _TABLES:
            _TABLES["est_cd"] = {(x["task"], x["init"]): x
                                 for f in ("out/TW_LOCASG_dn_base.jsonl", "out/TW_LOCASG_dn_base_test.jsonl",
                                           "out/TW_LOCASG_dn_base_train0.jsonl", "out/TW_LOCASG_dn_base_train1.jsonl",
                                           "out/TW_LOCASG_dn_base_reserved.jsonl")
                                 if (root / f).exists() for x in map(_json.loads, open(root / f))}
        c = _TABLES["est_cd"].get((task, init))
        if c is None or c.get("est_both") is None:
            return None
        out["obj_xy"] = np.asarray(c["est_both"][:2])
    return out


ASSIST_GAIN = 0.3
ASSIST_CLAMP_M = 0.01
UNIT_M = 0.05


def carry_assist(action, eef_xy, basket_xy):
    """TAPER-style bounded xy pull toward the basket, added to the executed action (units of 0.05 m).
    Only xy channels change; z, rotation and the gripper are untouched."""
    import numpy as _np
    a = _np.asarray(action, dtype=_np.float64).copy()
    e = _np.asarray(basket_xy, dtype=_np.float64) - _np.asarray(eef_xy, dtype=_np.float64)
    step = ASSIST_GAIN * e
    n = float(_np.linalg.norm(step))
    if n > ASSIST_CLAMP_M:
        step *= ASSIST_CLAMP_M / n
    a[:2] = _np.clip(a[:2] + step / UNIT_M, -1.0, 1.0)
    return a, step


class Twin:
    def __init__(self, real_ctrl, bddl, h, w, obj_name, EnvCls):
        self.real = real_ctrl
        self.sh = EnvCls(bddl_file_name=str(bddl), camera_heights=h, camera_widths=w)
        self.sh.seed(0)
        self.sh.reset()
        rr, rs = self.real.env, self.sh.env
        if (rr.sim.model.nq, rr.sim.model.nv) != (rs.sim.model.nq, rs.sim.model.nv):
            raise RuntimeError("TW_REFUSE shadow model differs nq/nv")
        rob = rs.robots[0]
        self.qidx = np.asarray(rob._ref_joint_pos_indexes, dtype=int)
        self.vidx = np.asarray(rob._ref_joint_vel_indexes, dtype=int)
        self.site = int(rob.eef_site_id)
        if int(rr.robots[0].eef_site_id) != self.site:
            raise RuntimeError("TW_REFUSE eef site id differs")
        jn = rs.objects_dict[obj_name].joints[-1]
        self.oq = int(rs.sim.model.get_joint_qpos_addr(jn)[0])
        self.obody = rs.objects_dict[obj_name].root_body
        m = rs.sim.model._model
        jids = [int(m.dof_jntid[v]) for v in self.vidx]
        self.lo = np.array([m.jnt_range[j][0] for j in jids])
        self.hi = np.array([m.jnt_range[j][1] for j in jids])
        self.lim = np.array([bool(m.jnt_limited[j]) for j in jids])
        self.q_prev = None
        mm = rs.sim.model
        self.bid = int(mm.body_name2id(rob.robot_model.root_body))
        self.base0 = np.array(m.body_pos[self.bid], dtype=np.float64).copy()
        self.kin_ep = None          # per-episode resolved kinematics ("ik" or "base"); reset by the runner

    def begin_episode(self):
        self.q_prev = None
        self.kin_ep = None

    def obj_pos(self):
        return self.real.env.sim.data.get_body_xpos(self.obody).copy()

    def _ik(self, sim, pt, Rt, iters=300):
        m, dd = sim.model._model, sim.data._data
        if self.q_prev is not None:
            dd.qpos[self.qidx] = self.q_prev
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        ep = er = None
        for _ in range(iters):
            mujoco.mj_kinematics(m, dd)
            mujoco.mj_comPos(m, dd)
            p = dd.site_xpos[self.site]
            R = dd.site_xmat[self.site].reshape(3, 3)
            ep = pt - p
            er = 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 2e-3:
                break
            mujoco.mj_jacSite(m, dd, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.vidx], jacr[:, self.vidx]])
            e = np.concatenate([ep, er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            q = dd.qpos[self.qidx] + dq
            q = np.where(self.lim, np.clip(q, self.lo, self.hi), q)
            dd.qpos[self.qidx] = q
        self.q_prev = dd.qpos[self.qidx].copy()
        return float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def _ikns(self, dd, pt, Rt, q, qref, iters=30, beta=0.2):
        """Posture model: damped least-squares IK plus a null-space pull toward qref (the same kind of term as the
        OSC controller's null-space torque toward its initial joints).  Works on the scratch data dd only."""
        m = self.sh.env.sim.model._model
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        q = np.asarray(q, dtype=np.float64).copy()
        I6, I7 = np.eye(6), np.eye(len(self.qidx))
        for _ in range(iters):
            dd.qpos[self.qidx] = q
            mujoco.mj_kinematics(m, dd)
            mujoco.mj_comPos(m, dd)
            p = dd.site_xpos[self.site]
            R = dd.site_xmat[self.site].reshape(3, 3)
            ep = pt - p
            er = 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))
            mujoco.mj_jacSite(m, dd, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.vidx], jacr[:, self.vidx]])
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * I6)
            dq = Jp @ np.concatenate([ep, er]) + (I7 - Jp @ J) @ (beta * (qref - q))
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            q = np.where(self.lim, np.clip(q + dq, self.lo, self.hi), q + dq)
        return q

    def observe(self, d_xy, kin="ik", d_arm=None, d_probe=None):
        """Shadow observation (robosuite obs dict) for offset d_xy; also returns diagnostics.
        kin: "ik" (arm re-posed by IK), "base" (whole robot translated by -d), "auto" (IK unless the first
        query's IK residual > AUTO_TOL_M, then "base" for the rest of the episode)."""
        m = self.sh.env.sim.model._model
        m.body_pos[self.bid] = self.base0
        # Full data copy (not set_state + forward): the real step's observation is rendered from the
        # kinematics computed BEFORE the last substep's integration, so forwarding would shift it by one
        # substep (~2 ms).  mj_copyData keeps that exactly, so d = 0 reproduces the real observation.
        sim = self.sh.env.sim
        rsim = self.real.env.sim
        mujoco.mj_copyData(sim.data._data, sim.model._model, rsim.data._data)
        d_obj = np.asarray(d_xy, dtype=np.float64)
        d = d_obj if d_arm is None else np.asarray(d_arm, dtype=np.float64)   # arm offset
        p_real = sim.data.site_xpos[self.site].copy()
        diag = dict(ik_ep=None, ik_er=None, kin=None)
        if np.any(d_obj != 0.0) or np.any(d != 0.0):
            d3 = np.array([d[0], d[1], 0.0])
            Rt = sim.data.site_xmat[self.site].reshape(3, 3).copy()
            sim.data.qpos[self.oq:self.oq + 2] -= d_obj
            k = kin if kin != "auto" else (self.kin_ep or "ik")
            if kin == "auto" and self.kin_ep is None and d_probe is not None:
                # decide once per episode from the full offset, not from the (possibly small) current one
                qs = sim.data.qpos[self.qidx].copy()
                pe, _ = self._ik(sim, p_real - np.array([d_probe[0], d_probe[1], 0.0]), Rt)
                sim.data.qpos[self.qidx] = qs
                self.q_prev = None
                self.kin_ep = k = ("base" if pe > AUTO_TOL_M else "ik")
            if k == "ik":
                qsave = sim.data.qpos[self.qidx].copy()
                ep, er = self._ik(sim, p_real - d3, Rt)
                if kin == "auto" and self.kin_ep is None:
                    if ep > AUTO_TOL_M:
                        k = "base"
                        sim.data.qpos[self.qidx] = qsave
                        self.q_prev = None
                    self.kin_ep = k
            if k == "base":
                m.body_pos[self.bid] = self.base0 - d3
                mujoco.mj_kinematics(m, sim.data._data)
                ep = float(np.linalg.norm(sim.data._data.site_xpos[self.site] - (p_real - d3)))
                er = 0.0
            diag.update(ik_ep=ep, ik_er=er, kin=k)
            sim.forward()
        else:
            self.q_prev = None
        self.sh.env._update_observables(force=True)
        obs = self.sh.env._get_observations()
        obs = dict(obs)
        # proprio: exact translation of the real reading (IK residual < 0.3 mm stays out of it)
        obs["robot0_eef_pos"] = p_real - np.array([d[0], d[1], 0.0])
        return obs, diag

    def close(self):
        try:
            self.sh.close()
        except Exception:
            pass


class Injector:
    def __init__(self, d, rate=None):
        self.d = np.asarray(d, dtype=np.float64)
        self.s = np.zeros(2)
        self.rate = INJ_RATE_M if rate is None else rate

    def back(self):
        n = float(np.linalg.norm(self.s))
        dl = -self.s if n <= self.rate else -self.s * (self.rate / n)
        self.s = self.s + dl
        return dl

    def step(self):
        rem = self.d - self.s
        n = float(np.linalg.norm(rem))
        dl = rem if n <= self.rate else rem * (self.rate / n)
        self.s = self.s + dl
        return dl


class Schedule:
    """d(t) bookkeeping, called once per query."""

    def __init__(self, variant, d0, z0):
        self.variant = variant
        self.handoff, self.use_img, self.use_prop, self.force_zero = VARIANTS[variant]
        self.d0 = np.zeros(2) if self.force_zero else np.asarray(d0, dtype=np.float64)
        self.z0 = float(z0)
        self.lift_q = None
        self.nq = 0

    def factors(self, obj_z):
        """(object factor f, arm factor g) for this query.  Non-progressive: g = f.  Progressive: before the
        lift the object is fully canonical (f = 1) while the arm offset grows over RAMP_IN_Q queries
        (g = (k+1)/RAMP_IN_Q, capped at 1); after the lift both follow the hand-off factor."""
        k = self.nq
        f = self.factor(obj_z)
        if self.variant in PROGRESSIVE and self.lift_q is None:
            return f, min(1.0, (k + 1) / float(RAMP_IN_Q))
        return f, f

    def factor(self, obj_z):
        k = self.nq
        self.nq += 1
        if self.lift_q is None and obj_z > self.z0 + LIFT_M:
            self.lift_q = k
        if self.lift_q is None:
            return 1.0
        if self.handoff == "hidden":
            return 1.0
        if self.handoff == "hard":
            return 0.0
        return max(0.0, 1.0 - (k - self.lift_q + 1) / float(RAMP_Q))


def merge(real_obs, shadow_obs, use_img, use_prop, img_keys, prop_keys):
    out = dict(real_obs)
    if use_img:
        for k in img_keys:
            out[k] = shadow_obs[k]
    if use_prop:
        for k in prop_keys:
            out[k] = shadow_obs[k]
    return out


# ---------------------------------------------------------------------------------------------------------------
# HF: full canonicalization.  The VLA sees the UNPERTURBED counterpart scene (same task, same init index, base tier):
# every object at its base position, the arm shown at (real eef - s) with the base-init joint configuration as IK
# warm start.  s starts at e0 = p_real(t0) - p_base(t0) and is steered (hidden: action += step, view -= step,
# <= INJ_RATE_M per step) to d = o_real - o_base before the lift and to db = basket_real - basket_base after it.
# After the lift the held object is shown at (real - s).
VARIANTS["HFU"] = ("hidden", True, True, False)
VARIANTS["HFT"] = ("hidden", True, True, False)
VARIANTS["HFE"] = ("hidden", True, True, False)
VARIANTS["HFT2"] = ("hidden", True, True, False)
VARIANTS["HFE2"] = ("hidden", True, True, False)
VARIANTS["HFT3"] = ("hidden", True, True, False)
VARIANTS["HFE3"] = ("hidden", True, True, False)
VARIANTS["HFT4"] = ("hidden", True, True, False)
VARIANTS["HFE4"] = ("hidden", True, True, False)
VARIANTS["HFU5"] = ("hidden", True, True, False)
VARIANTS["HFE5"] = ("hidden", True, True, False)
VARIANTS["HFU6"] = ("hidden", True, True, False)
VARIANTS["HFE6"] = ("hidden", True, True, False)
INJECT.add("HFU")
HIDDEN_BACK.add("HFU")
FULL = set(FULL_MODES)
QWARM = {"HFU5": "real", "HFE5": "real", "HFU6": "xfer", "HFE6": "xfer"}   # IK from the real joint angles: no null-space (elbow) drift; d = 0 gives the real arm


INJ_CMD_M = 0.04          # cap of the injected goal offset per step (m); ~1 cm/step of actual motion
OSC_KP = 150.0            # LIBERO OSC_POSE gains (critically damped), 25 substeps of 2 ms per 20 Hz step
OSC_KD = 2.0 * OSC_KP ** 0.5
OSC_SUB = 25
OSC_DT = 0.002


class FullCanon:
    def __init__(self, twin, EnvCls):
        self.tw = twin
        self.qwarm = False          # set by the runner after begin(): arm in QWARM
        self.EnvCls = EnvCls
        self.benv = None
        self.bbddl = None

    def _base_env(self, bddl):
        if self.bbddl != str(bddl):
            if self.benv is not None:
                try:
                    self.benv.close()
                except Exception:
                    pass
            self.benv = self.EnvCls(bddl_file_name=str(bddl), camera_heights=64, camera_widths=64)
            self.benv.seed(0)
            self.bbddl = str(bddl)
        return self.benv

    @staticmethod
    def _qaddr(rs, ob):
        return int(rs.sim.model.get_joint_qpos_addr(ob.joints[-1])[0]) if ob.joints else None

    def begin(self, base_bddl, base_state, obj, basket, n_wait=10, ref=None, est=None, lift="truth", held="truth"):
        """ref: precomputed canonical scene (canon_ref) -> no base env at run time.
        est: dict(obj_xy, basket_xy, ref_obj_xy, ref_basket_xy) -> d / db from the camera estimates (real minus the
        same estimator on the canonical scene) instead of the simulator.  lift: "truth" | "proprio".
        held: "truth" (held object drawn at its real pose - s) | "rigid" (drawn rigidly attached to the shadow
        gripper from the moment the gripper started closing; its pose is never read)."""
        tw = self.tw
        if ref is None:
            env = self._base_env(base_bddl)
            env.reset()
            env.set_init_state(np.asarray(base_state, dtype=np.float64))
            for _ in range(n_wait):
                env.step([0, 0, 0, 0, 0, 0, -1])
            rs = env.env
            self.nom_q = {}
            for n, ob in rs.objects_dict.items():
                a = self._qaddr(rs, ob)
                if a is not None:
                    self.nom_q[n] = rs.sim.data.qpos[a:a + 7].copy()
            rob = rs.robots[0]
            self.q_c0 = rs.sim.data.qpos[np.asarray(rob._ref_joint_pos_indexes, dtype=int)].copy()
            self.p_c0 = rs.sim.data.site_xpos[int(rob.eef_site_id)].copy()
            o_c = rs.sim.data.get_body_xpos(rs.objects_dict[obj].root_body).copy()
            b_c = rs.sim.data.get_body_xpos(rs.objects_dict[basket].root_body).copy()
        else:
            self.nom_q = {k: np.asarray(v, dtype=np.float64).copy() for k, v in ref["nom_q"].items()}
            self.q_c0 = np.asarray(ref["q_c0"], dtype=np.float64).copy()
            self.p_c0 = np.asarray(ref["p_c0"], dtype=np.float64).copy()
            o_c = np.asarray(ref["obj"], dtype=np.float64)
            b_c = np.asarray(ref["basket"], dtype=np.float64)
        rr = tw.real.env
        p_r = rr.sim.data.site_xpos[tw.site].copy()          # proprioception
        self.obj, self.basket = obj, basket
        self.lift_mode, self.held_mode = lift, held
        robr = rr.robots[0]
        self.gidx = np.asarray(robr._ref_gripper_joint_pos_indexes, dtype=int)
        self.close_t = None
        self.p_close = None
        self.s_close = None
        self.anc = None           # (shadow hand position, hand rotation, real hand z) at the grip moment
        self.gap_at_lift = None
        self.held_err = []        # diagnostic only: |drawn - true held pose| (mm, deg), never fed back
        self.held_q = None        # last drawn pose of the held object (shadow frame)
        self.free_q = None        # drawn pose of the target after it was let go (None: canonical pose)
        self.g_cmd = None
        self.n_small = 0
        self.n_open = 0
        self.drops = []
        self.relocate = None      # set by the runner: () -> real target xy or None (one camera localisation)
        self.grasp = False        # phys: fingers closed on something (object drawn attached from here)
        self.grasp_gap = None
        self.gap_prev = None
        self.n_still = 0
        self.n_wide = 0
        self.z_low = None
        self.grasp_step = None
        self.gap_open = None
        if est is None:
            o_r = rr.sim.data.get_body_xpos(rr.objects_dict[obj].root_body).copy()
            b_r = rr.sim.data.get_body_xpos(rr.objects_dict[basket].root_body).copy()
            self.d = np.array([o_r[0] - o_c[0], o_r[1] - o_c[1], 0.0])
            self.db = np.array([b_r[0] - b_c[0], b_r[1] - b_c[1], 0.0])
        else:
            dd = np.asarray(est["obj_xy"][:2]) - np.asarray(est["ref_obj_xy"][:2])
            bb = np.asarray(est["basket_xy"][:2]) - np.asarray(est["ref_basket_xy"][:2])
            self.d = np.array([dd[0], dd[1], 0.0])
            self.db = np.array([bb[0], bb[1], 0.0])
        self.e0 = p_r - self.p_c0
        self.x = np.zeros(3)      # modelled actual displacement produced by the injected commands
        self.v = np.zeros(3)
        self.s = self.e0.copy()
        # true object height: drives the lift only when lift == "truth"; otherwise it is logged for diagnosis only
        self.z0 = float(rr.sim.data.get_body_xpos(rr.objects_dict[obj].root_body)[2])
        self.true_lift_step = None
        self.held = False
        self.lift_step = None
        self.nstep = 0
        tw.begin_episode()
        tw.q_prev = self.q_c0.copy()
        self.xa = self.xb = None
        # kinematics for the episode: IK unless it cannot reach (start - d) within AUTO_TOL_M
        sim = tw.sh.env.sim
        mujoco.mj_copyData(sim.data._data, sim.model._model, rr.sim.data._data)
        Rt = sim.data.site_xmat[tw.site].reshape(3, 3).copy()
        pe, _ = tw._ik(sim, p_r - self.d, Rt)
        self.kin = "base" if pe > AUTO_TOL_M else "ik"
        tw.q_prev = self.q_c0.copy()
        self.xa = self.xb = None
        return dict(d=self.d.tolist(), db=self.db.tolist(), e0=self.e0.tolist(), kin=self.kin, probe_ep=pe)

    def obj_z(self):
        rr = self.tw.real.env
        return float(rr.sim.data.get_body_xpos(rr.objects_dict[self.obj].root_body)[2])

    def _eef(self):
        return self.tw.real.env.sim.data.site_xpos[self.tw.site].copy()

    def _gap(self):
        q = self.tw.real.env.sim.data.qpos[self.gidx]
        return float(abs(q[0] - q[1])) if len(q) >= 2 else float(abs(q[0]))

    def update(self, step=False):
        if self.true_lift_step is None and self.obj_z() > self.z0 + LIFT_M:
            self.true_lift_step = self.nstep               # diagnostic only unless lift == "truth"
        if self.lift_mode == "phys":
            if step:
                self._update_phys()
            return
        if self.held:
            if self.held_mode == "gripr" and step:      # counted once per control step
                self.n_open = self.n_open + 1 if (self.g_cmd is not None and self.g_cmd <= 0) else 0
                if self.n_open >= DROP_MIN_STEPS:
                    self._unhold("release")
                elif self._gap() < GAP_MIN_M:
                    self.n_small += 1
                    if self.n_small >= DROP_MIN_STEPS:
                        self._unhold("drop")
                else:
                    self.n_small = 0
            return
        if self.lift_mode == "truth":
            if self.true_lift_step is not None:
                self.held = True
                self.lift_step = self.nstep
            return
        # proprioception only: the gripper has been commanded closed for CLOSE_MIN_STEPS, the fingers stopped
        # apart (something between them) and the hand rose LIFT_M above where the closing started
        if (self.close_t is not None and self.nstep - self.close_t >= CLOSE_MIN_STEPS
                and self._eef()[2] > self.p_close[2] + LIFT_M and self._gap() > GAP_MIN_M):
            self.held = True
            self.lift_step = self.nstep
            self.gap_at_lift = self._gap()

    def _update_phys(self):
        """Once per control step.  Fingers only; the gripper command is not read."""
        gap = self._gap()
        if self.gap_open is None:
            self.gap_open = gap
        self.gap_open = max(self.gap_open, gap)
        still = self.gap_prev is not None and abs(gap - self.gap_prev) < GAP_STILL_M
        self.gap_prev = gap
        pe = self._eef()
        if not self.grasp:
            closed_on = GAP_MIN_M < gap < self.gap_open - GAP_SHUT_M
            self.n_still = self.n_still + 1 if (still and closed_on) else 0
            if self.n_still >= DROP_MIN_STEPS:
                Rr = self.tw.real.env.sim.data.site_xmat[self.tw.site].reshape(3, 3).copy()
                self.anc = (pe - self.s, Rr, float(pe[2]))
                self.grasp, self.grasp_gap, self.grasp_step = True, gap, self.nstep
                self.z_low = float(pe[2])
                self.n_small = self.n_wide = 0
            return
        # grasped (held or not yet lifted)
        self.n_wide = self.n_wide + 1 if gap > self.grasp_gap + GAP_REL_M else 0
        self.n_small = self.n_small + 1 if gap < GAP_MIN_M else 0
        if self.n_wide >= DROP_MIN_STEPS:
            self._unhold("release")
            return
        if self.n_small >= DROP_MIN_STEPS and not NO_DROP:     # NO_DROP: AB7D ablation only (default False)
            self._unhold("drop")
            return
        if not self.held:
            self.z_low = min(self.z_low, float(pe[2]))
            if pe[2] > self.z_low + LIFT_M:
                self.held = True
                self.lift_step = self.nstep
                self.gap_at_lift = gap

    def _unhold(self, why):
        rr = self.tw.real.env
        true = rr.sim.data.get_body_xpos(rr.objects_dict[self.obj].root_body)[:2].copy()   # diagnostic only
        hq = self.held_q
        guess = None if hq is None else np.array([hq[0] + self.s[0], hq[1] + self.s[1]])
        o, src = None, "guess"
        if why == "drop" and self.relocate is not None:
            try:
                o = self.relocate()
            except Exception:
                o = None
            if o is not None:
                o, src = np.asarray(o, dtype=np.float64)[:2], "camera"
        if o is None:
            o = guess
        if why == "drop" and o is not None:
            nom = self.nom_q[self.obj][:2]
            self.d = np.array([o[0] - nom[0], o[1] - nom[1], 0.0])
            self.free_q = None
        else:
            self.d = self.s.copy()
            if hq is not None:
                fq = np.asarray(self.nom_q[self.obj], dtype=np.float64).copy()
                fq[:2] = hq[:2]
                self.free_q = fq
        self.drops.append(dict(step=self.nstep, why=why, src=src,
                               err_mm=None if o is None else round(1000 * float(np.linalg.norm(o - true)), 1)))
        self.held = False
        self.close_t = None
        self.anc = None
        self.n_small = 0
        self.n_open = 0
        self.grasp = False
        self.n_still = 0
        self.n_wide = 0

    def inject(self, action):
        """Hidden steering for one control step.  Adds an injection command (m, capped at INJ_CMD_M) to the
        action's xyz, clips to [-1, 1], and advances a linear model of the OSC response to the EFFECTIVE injected
        command (superposition: the arm's response is linear in the commands), so the view offset s = e0 + x
        tracks the displacement the injection actually produced, not the commanded one."""
        self.nstep += 1
        g = float(np.asarray(action)[-1])
        self.g_cmd = g
        if self.lift_mode == "phys":
            pass                          # grasp state from the fingers (update -> _update_phys)
        elif g > 0:                       # LIBERO: +1 close, -1 open
            if self.close_t is None:
                self.close_t = self.nstep
                self.p_close = self._eef()
                self.s_close = self.s.copy()
            if not self.held:
                pe = self._eef()
                if self.anc is None or pe[2] < self.anc[2]:
                    Rr = self.tw.real.env.sim.data.site_xmat[self.tw.site].reshape(3, 3).copy()
                    self.anc = (pe - self.s, Rr, float(pe[2]))
        elif not self.held:
            self.close_t = None
            self.anc = None
        self.update(step=True)
        tgt = (self.db if self.held else self.d) - self.e0
        rem = tgt - self.x
        n = float(np.linalg.norm(rem))
        c = rem if n <= INJ_CMD_M else rem * (INJ_CMD_M / n)
        a = np.asarray(action, dtype=np.float64).copy()
        new = np.clip(a[:3] + c / UNIT_M, -1.0, 1.0)
        c_eff = (new - a[:3]) * UNIT_M
        a[:3] = new
        x0 = self.x.copy()
        for _ in range(OSC_SUB):
            acc = OSC_KP * (x0 + c_eff - self.x) - OSC_KD * self.v
            self.v = self.v + acc * OSC_DT
            self.x = self.x + self.v * OSC_DT
        self.s = self.e0 + self.x
        return a

    def observe(self):
        tw = self.tw
        self.update()
        sim = tw.sh.env.sim
        m = sim.model._model
        m.body_pos[tw.bid] = tw.base0
        rr = tw.real.env
        if _AUD["nocopy"]:                    # AB7C audit only (see the end of this file)
            _nocopy_state(self, m, sim.data._data, rr)
        else:
            mujoco.mj_copyData(sim.data._data, m, rr.sim.data._data)
        p_real = sim.data.site_xpos[tw.site].copy()
        Rt = sim.data.site_xmat[tw.site].reshape(3, 3).copy()
        rs = tw.sh.env
        for n, ob in rs.objects_dict.items():
            a = self._qaddr(rs, ob)
            if a is None or n not in self.nom_q:
                continue
            if n == self.obj and self.held_mode == "static":   # AB7H ablation only: target never follows the hand
                sim.data.qpos[a:a + 7] = self.nom_q[n]
            elif (n == self.obj and (self.held or self.grasp) and self.held_mode in ("grip", "gripr")
                    and self.anc is not None):
                # attached to the shadow gripper (full pose) from the grip moment
                base = self.nom_q[n] if self.free_q is None else self.free_q
                dR = Rt @ self.anc[1].T
                q = np.asarray(base, dtype=np.float64).copy()
                q[:3] = (p_real - self.s) + dR @ (base[:3] - self.anc[0])
                qd = np.zeros(4)
                mujoco.mju_mat2Quat(qd, dR.ravel())
                qn = np.zeros(4)
                mujoco.mju_mulQuat(qn, qd, np.asarray(base[3:7], dtype=np.float64))
                q[3:7] = qn
                tq = sim.data.qpos[a:a + 7].copy()           # true held pose (diagnostic only)
                tq[:3] -= self.s
                dq = np.zeros(4)
                mujoco.mju_mulQuat(dq, tq[3:7], np.array([qn[0], -qn[1], -qn[2], -qn[3]]))
                ang = 2 * np.degrees(np.arccos(min(1.0, abs(float(dq[0])))))
                self.held_err.append((1000 * float(np.linalg.norm(q[:3] - tq[:3])), float(ang)))
                self.held_q = q.copy()
                sim.data.qpos[a:a + 7] = q
            elif n == self.obj and not self.held and not self.grasp and self.free_q is not None:
                sim.data.qpos[a:a + 7] = self.free_q
            elif n == self.obj and self.held and self.held_mode == "rigid" and self.p_close is not None:
                # attached to the shadow gripper: canonical pose + shadow-hand motion since the closing started
                q = self.nom_q[n].copy()
                q[:3] += (p_real - self.s) - (self.p_close - self.s_close)
                sim.data.qpos[a:a + 7] = q
            elif n == self.obj and self.held:
                sim.data.qpos[a:a + 2] -= self.s[:2]
                sim.data.qpos[a + 2] -= self.s[2]
            else:
                sim.data.qpos[a:a + 7] = self.nom_q[n]
        if self.kin == "ik":
            if self.qwarm == "xfer":
                qr = sim.data.qpos[tw.qidx].copy()
                if getattr(tw, "scr", None) is None:
                    tw.scr = mujoco.MjData(m)
                if self.xa is None:
                    self.xa, self.xb = qr.copy(), qr.copy()
                self.xa = tw._ikns(tw.scr, p_real, Rt, self.xa, self.q_c0)
                self.xb = tw._ikns(tw.scr, p_real - self.s, Rt, self.xb, self.q_c0)
                tw.q_prev = qr + (self.xb - self.xa)
            elif self.qwarm:
                tw.q_prev = None    # start from the real joint angles (copied in with mj_copyData above)
            ep, er = tw._ik(sim, p_real - self.s, Rt)
        else:
            m.body_pos[tw.bid] = tw.base0 - self.s
            mujoco.mj_kinematics(m, sim.data._data)
            ep = float(np.linalg.norm(sim.data._data.site_xpos[tw.site] - (p_real - self.s)))
        sim.forward()
        rs._update_observables(force=True)
        obs = dict(rs._get_observations())
        obs["robot0_eef_pos"] = p_real - self.s
        return obs, dict(ik_ep=ep, kin=self.kin, held=self.held, s=[round(float(v), 4) for v in self.s],
                         lift_step=self.lift_step, true_lift_step=self.true_lift_step, gap_at_lift=self.gap_at_lift,
                         held_err=(None if not self.held_err else [round(v, 1) for v in self.held_err[-1]]),
                         drops=len(self.drops))


# ---- ablations of HFE5 (defined after the HFE5 freeze, 12-05; the HFE5 path is unchanged) ----
# HFT5: true d / db instead of the camera estimate.  HIM5: canonical images only (real proprio).
# HPR5: canonical proprio only (real images).  All with the real-joint IK warm start, like HFE5.
FULL_MODES.update({"HFT5": ("truth", "phys", "gripr"), "HIM5": ("cd", "phys", "gripr"),
                   "HPR5": ("cd", "phys", "gripr")})
FULL |= {"HFT5", "HIM5", "HPR5"}
QWARM.update({"HFT5": "real", "HIM5": "real", "HPR5": "real"})
VARIANTS["HFT5"] = ("hidden", True, True, False)
VARIANTS["HIM5"] = ("hidden", True, False, False)
VARIANTS["HPR5"] = ("hidden", False, True, False)


# ---- identification-error sensitivity (defined after the HFE5 freeze, 12-05 night; HFE5 path unchanged) ----
# HFN<k>: HFT5 (true d, physical grasp, real-joint warm start) with d moved by exactly k cm in a random direction that
# is fixed per scene (seeded by the canonical scene state, which differs per init).  The runners already pass CT.QWARM[arm] to fc.qwarm after
# begin(); a str subclass equal to "real" carries the error size, so no runner changes.  The error is added at the
# first observe() of the episode, i.e. the whole episode runs with the wrong canonical offset.
class _QW(str):
    dn = 0.0


def _qw(m):
    q = _QW("real")
    q.dn = float(m)
    return q


DNOISE = {"HFN1": 0.01, "HFN2": 0.02, "HFN4": 0.04, "HFN8": 0.08}
for _k, _m in DNOISE.items():
    FULL_MODES[_k] = ("truth", "phys", "gripr")
    FULL.add(_k)
    QWARM[_k] = _qw(_m)
    VARIANTS[_k] = ("hidden", True, True, False)
_fc_begin0, _fc_observe0 = FullCanon.begin, FullCanon.observe


def _fc_begin_n(self, *a, **k):
    self._dn_pending = True
    self.d_noise = None
    import zlib
    self._dn_seed = zlib.crc32(np.asarray(a[1] if len(a) > 1 else k["base_state"], dtype=np.float64).tobytes())
    return _fc_begin0(self, *a, **k)


def _fc_observe_n(self):
    if getattr(self, "_dn_pending", False):
        self._dn_pending = False
        m = float(getattr(self.qwarm, "dn", 0.0) or 0.0)
        if m > 0:
            a = float(np.random.default_rng(self._dn_seed).uniform(0.0, 2.0 * np.pi))
            self.d_noise = m * np.array([np.cos(a), np.sin(a), 0.0])
            self.d = self.d + self.d_noise
    return _fc_observe0(self)


FullCanon.begin, FullCanon.observe = _fc_begin_n, _fc_observe_n


# ---- twin-fidelity ablation (defined after the HFE5 freeze, 12-05 night; HFE5 path unchanged) ----
# HFE5 with a deliberately imperfect twin: only the SHADOW model is altered (the real scene, the camera
# identification and the executed-action path are untouched).  Applied once per Twin, at the first observe():
#   cam   : agentview and wrist camera poses off by dp metres along a fixed direction and rotated by da degrees about a
#           fixed axis (a calibration error is systematic, so one direction per arm, the same for every episode)
#   tint  : every object material colour scaled per channel by (1 - a, 1, 1 + a) (a fixed colour cast)
#   swap  : the target object drawn with another object's materials (wrong appearance model)
#   light : light and headlight diffuse/ambient scaled by k, light positions moved by dp metres
# Carried like HFN: a str subclass equal to "real" in QWARM (the runners already pass it to fc.qwarm).
class _QF(str):
    fid = None


def _qf(spec):
    q = _QF("real")
    q.fid = tuple(spec)
    return q


TWIN_FID = {"HFC1": ("cam", 0.01, 1.0), "HFC2": ("cam", 0.02, 2.0), "HFC4": ("cam", 0.04, 4.0),
            "HFM1": ("tint", 0.2), "HFM2": ("swap",), "HFL1": ("light", 0.6, 0.0), "HFL2": ("light", 1.4, 0.5)}
for _k, _v in TWIN_FID.items():
    FULL_MODES[_k] = ("cd", "phys", "gripr")
    FULL.add(_k)
    QWARM[_k] = _qf(_v)
    VARIANTS[_k] = ("hidden", True, True, False)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def apply_twin_fid(tw, obj, spec):
    """Alter the shadow model of Twin tw in place; returns a short description (printed once per Twin)."""
    rs = tw.sh.env
    m = rs.sim.model._model
    kind = spec[0]
    rng = np.random.default_rng(20261205)
    if kind == "cam":
        dp, da = spec[1], spec[2]
        u, ax = _unit(rng), _unit(rng)
        h = np.radians(da) / 2.0
        qe = np.array([np.cos(h), *(np.sin(h) * ax)])
        out = []
        for name in ("agentview", "robot0_eye_in_hand"):
            c = rs.sim.model.camera_name2id(name)
            m.cam_pos[c] = m.cam_pos[c] + dp * u
            q = _qmul(qe, m.cam_quat[c])
            m.cam_quat[c] = q / np.linalg.norm(q)
            out.append(name)
        return "cam %s dp=%.3f m along %s, da=%.1f deg about %s" % (out, dp, np.round(u, 3), da, np.round(ax, 3))
    roots = {n: int(rs.sim.model.body_name2id(o.root_body)) for n, o in rs.objects_dict.items()}
    gb = np.asarray(m.body_rootid)[np.asarray(m.geom_bodyid)]
    if kind == "tint":
        a = spec[1]
        f = np.array([1.0 - a, 1.0, 1.0 + a])        # fixed colour cast (a random draw can come out mild)
        mats = sorted({int(m.geom_matid[g]) for g in range(m.ngeom)
                       if gb[g] in roots.values() and int(m.geom_matid[g]) >= 0})
        for mid in mats:
            m.mat_rgba[mid][:3] = np.clip(m.mat_rgba[mid][:3] * f, 0.0, 1.0)
        return "tint %d object materials by %s" % (len(mats), np.round(f, 3))
    if kind == "swap":
        tgt = [g for g in range(m.ngeom) if gb[g] == roots[obj] and int(m.geom_matid[g]) >= 0]
        donor = None
        for n, r in roots.items():
            if n == obj:
                continue
            mats = [int(m.geom_matid[g]) for g in range(m.ngeom) if gb[g] == r and int(m.geom_matid[g]) >= 0]
            if mats and set(mats) != {int(m.geom_matid[g]) for g in tgt}:
                donor = (n, mats[0])
                break
        for g in tgt:
            m.geom_matid[g] = donor[1]
        return "swap: %d geoms of %s drawn with the material of %s" % (len(tgt), obj, donor[0])
    if kind == "light":
        k, dp = spec[1], spec[2]
        u = _unit(rng)
        m.light_diffuse[:] = np.clip(m.light_diffuse * k, 0.0, 1.0)
        m.light_ambient[:] = np.clip(m.light_ambient * k, 0.0, 1.0)
        m.light_pos[:] = m.light_pos + dp * u
        m.vis.headlight.diffuse[:] = np.clip(np.asarray(m.vis.headlight.diffuse) * k, 0.0, 1.0)
        m.vis.headlight.ambient[:] = np.clip(np.asarray(m.vis.headlight.ambient) * k, 0.0, 1.0)
        return "light x%.2f, %d lights moved %.2f m along %s" % (k, m.nlight, dp, np.round(u, 3))
    raise ValueError(kind)


_fc_observe_f0 = FullCanon.observe


def _fc_observe_f(self):
    spec = getattr(self.qwarm, "fid", None)
    if spec and getattr(self.tw, "_fid", None) != spec:
        msg = apply_twin_fid(self.tw, self.obj, spec)
        self.tw._fid = spec
        print("TW_FID %s" % msg, flush=True)
    return _fc_observe_f0(self)


FullCanon.observe = _fc_observe_f


# ---- no-op gate (defined 12-06 after the test run; HFE5 path unchanged) ----
# HFG5 = HFE5, except: if the start-up estimate says nothing moved (object AND destination offsets both below
# GATE_M), the episode runs as BASE (real observation, raw action).  On the unperturbed tiers the estimate is exactly
# 0; on every perturbed episode of both suites it is >= 3.6 cm, so the gate never touches a perturbed episode.
GATE_M = 0.02
GATED = {"HFG5": "HFE5"}
for _g, _b in GATED.items():
    FULL_MODES[_g] = FULL_MODES[_b]
    FULL.add(_g)
    QWARM[_g] = QWARM[_b]
    VARIANTS[_g] = VARIANTS[_b]


def gate_off(arm, fc):
    """True if arm is gated and both estimated offsets are below GATE_M (call right after fc.begin)."""
    if arm not in GATED:
        return False
    return max(float(np.linalg.norm(np.asarray(fc.d)[:2])), float(np.linalg.norm(np.asarray(fc.db)[:2]))) < GATE_M


def gate_info(fc, loc=None):
    return dict(off=True, gated=True, d=[float(v) for v in np.asarray(fc.d)[:3]],
                db=[float(v) for v in np.asarray(fc.db)[:3]], loc=loc)


# ---- sensitivity arms (defined 12-06 after the test run; HFE5 path unchanged) ----
# HFE5 with ONE threshold of the grasp / lift / drop detector changed (halved or doubled), set only while this
# FullCanon runs observe / update / inject.  Carried like HFN: a str subclass equal to "real" in QWARM.
class _QP(str):
    par = None


def _qp(par):
    q = _QP("real")
    q.par = dict(par)
    return q


SENS = {"HSL15": {"LIFT_M": 0.015}, "HSL60": {"LIFT_M": 0.06},
        "HSG07": {"GAP_MIN_M": 0.007}, "HSG13": {"GAP_MIN_M": 0.013},
        "HSS02": {"GAP_STILL_M": 0.00025}, "HSS10": {"GAP_STILL_M": 0.001},
        "HSD1": {"DROP_MIN_STEPS": 1}, "HSD4": {"DROP_MIN_STEPS": 4}}
for _k, _v in SENS.items():
    FULL_MODES[_k] = ("cd", "phys", "gripr")
    FULL.add(_k)
    QWARM[_k] = _qp(_v)
    VARIANTS[_k] = ("hidden", True, True, False)


def _with_par(fn):
    def w(self, *a, **k):
        par = getattr(self.qwarm, "par", None)
        if not par:
            return fn(self, *a, **k)
        g = globals()
        keep = {n: g[n] for n in par}
        g.update(par)
        try:
            return fn(self, *a, **k)
        finally:
            g.update(keep)
    return w


FullCanon.observe = _with_par(FullCanon.observe)
FullCanon.update = _with_par(FullCanon.update)
FullCanon.inject = _with_par(FullCanon.inject)


# ---- HFE7 / HFG7 (extension round, defined 12-06 evening on libero_goal DEV inits only) ----
# Diagnosis (TG dev, replayed BASE successes, out/TG_GAP_*_BASE.jsonl): a bowl gripped by its thin rim closes the
# fingers to 3.7-5.2 mm, an empty closure to 1.9-2.4 mm; GAP_MIN_M = 10 mm read every rim grasp as "closed on
# nothing" (no lift, false drops), while with all-truth canonicalisation (HFU5) the bowl tasks were at BASE level.
# HFE7 = HFE5 with GAP_MIN_M = 3 mm (between the two); nothing else changes.  HFG7 = HFE7 + the no-op gate (as HFG5)
# + task scope: the corrector re-targets the first object the robot picks up, so an instruction that does not start
# with picking / putting / placing an object (open ..., push ..., turn on ...) runs as BASE.  Every libero_object
# instruction ("pick up the X and place it in the basket") is in scope.
import re as _re

SCOPE_RE = _re.compile(r"^\s*(pick|put|place)\b", _re.I)


def in_scope(instruction):
    return bool(SCOPE_RE.match(str(instruction or "")))


V7 = {"HFE7": "cd", "HFT7": "truth"}
for _k, _src in V7.items():
    FULL_MODES[_k] = (_src, "phys", "gripr")
    FULL.add(_k)
    QWARM[_k] = _qp({"GAP_MIN_M": 0.003})
    VARIANTS[_k] = ("hidden", True, True, False)
GATED["HFG7"] = "HFE7"
FULL_MODES["HFG7"] = FULL_MODES["HFE7"]
FULL.add("HFG7")
QWARM["HFG7"] = QWARM["HFE7"]
VARIANTS["HFG7"] = VARIANTS["HFE7"]
SCOPED = {"HFG7"}


# ---- HFG7 component ablations (defined 12-07 01:30, after the HFG7 freeze; the HFG7 path is unchanged) ----
# Each arm = HFG7 with exactly ONE component removed; everything else (camera identification, GAP_MIN 3 mm, gate,
# task scope, real-joint IK warm start) as HFG7.
#   AB7I  no proprio canonicalisation (canonical images, real proprio)
#   AB7P  no image canonicalisation (real images, canonical proprio)
#   AB7H  no held-object tracking (the target stays drawn at its canonical pose while the real hand carries it)
#   AB7D  no drop handling (fingers closed on nothing never trigger a drop / camera re-localisation)
#   AB7Q  no IK warm start from the real joint angles (IK starts from the previous shadow solution, as HFE4)
#   AB7G  no no-op gate (HFE7 + task scope)
#   AB7S  no task scope (HFE7 + gate)
#   AB7W  GAP_MIN 10 mm instead of 3 mm (gate + scope)
def _ab(par, warm=True):
    q = _QP("real" if warm else "")      # "" is falsy: observe() then skips the real-joint warm start
    q.par = dict(par)
    return q


_G3 = {"GAP_MIN_M": 0.003}
ABL7 = {"AB7I": ("gripr", _ab(_G3), (True, False)), "AB7P": ("gripr", _ab(_G3), (False, True)),
        "AB7H": ("static", _ab(_G3), (True, True)), "AB7D": ("gripr", _ab(dict(_G3, NO_DROP=True)), (True, True)),
        "AB7Q": ("gripr", _ab(_G3, warm=False), (True, True)), "AB7G": ("gripr", _ab(_G3), (True, True)),
        "AB7S": ("gripr", _ab(_G3), (True, True)), "AB7W": ("gripr", _ab({"GAP_MIN_M": 0.010}), (True, True))}
for _k, (_held, _q, (_img, _prop)) in ABL7.items():
    FULL_MODES[_k] = ("cd", "phys", _held)
    FULL.add(_k)
    QWARM[_k] = _q
    VARIANTS[_k] = ("hidden", _img, _prop, False)
    if _k != "AB7G":
        GATED[_k] = "HFE7"
    if _k != "AB7S":
        SCOPED.add(_k)


# ---- twin input audit AB7C (defined 12-07 12:40, after the HFG7 freeze; the HFG7 path is unchanged) ----
# Question: does the twin use privileged scene state?  HFG7 copies the full simulator state into the twin
# (mj_copyData) and then overwrites every free object (canonical table, held-object rule) and the arm (IK).  AB7C
# builds the twin state WITHOUT that copy: model defaults (mj_resetData) + the robot's own arm joint angles and finger
# joints (proprioception) + the canonical table.  The policy acts on the AB7C observation.  At every query the HFG7
# observation is rendered as well, and the largest image / proprio difference is kept in self.aud (runner: hf.aud),
# together with the joints that neither the robot nor the canonical table sets ("uncovered").
AUDIT_NOCOPY = False
_AUD = {"nocopy": False}
_PROP_AUD = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")


def _nocopy_state(fc, m, d, rr):
    tw = fc.tw
    mujoco.mj_resetData(m, d)
    q = rr.sim.data.qpos
    d.qpos[tw.qidx] = q[tw.qidx]          # arm joint angles (proprioception)
    d.qpos[fc.gidx] = q[fc.gidx]          # finger joints (proprioception)
    mujoco.mj_kinematics(m, d)
    # end-effector pose as the robot reports it (proprioception; robosuite samples it inside the physics step, so it
    # can differ from the forward kinematics of the current joint angles by up to one substep of motion)
    d.site_xpos[tw.site] = rr.sim.data.site_xpos[tw.site]
    d.site_xmat[tw.site] = np.asarray(rr.sim.data.site_xmat[tw.site]).ravel()
    if getattr(fc, "aud", None) is None:
        cov = set(int(i) for i in tw.qidx) | set(int(i) for i in fc.gidx)
        rs = tw.sh.env
        for n, ob in rs.objects_dict.items():
            a = fc._qaddr(rs, ob)
            if a is not None and n in fc.nom_q:
                cov |= set(range(a, a + 7))
        unc = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or str(j)
               for j in range(m.njnt) if int(m.jnt_qposadr[j]) not in cov]
        fc.aud = dict(n=0, img_max=0, img_mean=0.0, img_frac=0.0, prop_max=0.0, uncovered=unc)


_observe_g7 = FullCanon.observe
_begin_g7 = FullCanon.begin


def _begin_audit(self, *a, **k):
    self.aud = None
    return _begin_g7(self, *a, **k)


def _observe_audit(self):
    if not (getattr(self.qwarm, "par", None) or {}).get("AUDIT_NOCOPY"):
        return _observe_g7(self)
    _AUD["nocopy"] = False
    ref, _ = _observe_g7(self)                      # HFG7 observation (state copy), comparison only
    ref = {k: np.array(v, copy=True) for k, v in ref.items() if isinstance(v, np.ndarray)}
    _AUD["nocopy"] = True
    try:
        obs, info = _observe_g7(self)               # AB7C observation (no state copy): given to the policy
    finally:
        _AUD["nocopy"] = False
    a = self.aud
    for k, v in ref.items():
        if k not in obs:
            continue
        if k.endswith("_image"):
            dd = np.abs(np.asarray(obs[k], dtype=np.int32) - v.astype(np.int32))
            a["img_max"] = max(a["img_max"], int(dd.max()))
            a["img_mean"] = max(a["img_mean"], float(dd.mean()))
            a["img_frac"] = max(a["img_frac"], float(np.mean(dd.reshape(-1, dd.shape[-1]).max(axis=1) > 0)))
        elif k in _PROP_AUD:
            a["prop_max"] = max(a["prop_max"], float(np.abs(np.asarray(obs[k], dtype=np.float64) - v).max()))
    a["n"] += 1
    return obs, info


FullCanon.begin = _begin_audit
FullCanon.observe = _observe_audit
ABL7["AB7C"] = ("gripr", _ab(dict(_G3, AUDIT_NOCOPY=True)), (True, True))
FULL_MODES["AB7C"] = ("cd", "phys", "gripr")
FULL.add("AB7C")
QWARM["AB7C"] = ABL7["AB7C"][1]
VARIANTS["AB7C"] = ("hidden", True, True, False)
GATED["AB7C"] = "HFE7"
SCOPED.add("AB7C")


# ---- extension round 3 (defined 12-07 22:40, after the HFG7 freeze; the HFG7 path is unchanged) ----
#   AB7N  no perception alignment: real images AND real proprio go to the policy; the estimator, the hidden steering
#         state s_t, grasp-state tracking, gate and task scope are exactly those of HFG7 (strict counterpart of ASC).
#   HFGF  HFG7 with ONE canonical scene per task: the canonical table and the canonical estimator reference of init
#         CANON_FIXED["HFGF"] (= 20, the first development init) serve every episode, instead of the scene's own init.
ABL7["AB7N"] = ("gripr", _ab(_G3), (False, False))
FULL_MODES["AB7N"] = ("cd", "phys", "gripr")
FULL.add("AB7N")
QWARM["AB7N"] = ABL7["AB7N"][1]
VARIANTS["AB7N"] = ("hidden", False, False, False)
GATED["AB7N"] = "HFE7"
SCOPED.add("AB7N")
CANON_FIXED = {"HFGF": 20}
FULL_MODES["HFGF"] = FULL_MODES["HFG7"]
FULL.add("HFGF")
QWARM["HFGF"] = QWARM["HFG7"]
VARIANTS["HFGF"] = VARIANTS["HFG7"]
GATED["HFGF"] = "HFE7"
SCOPED.add("HFGF")


def canon_init(arm, init):
    """init index whose canonical scene serves this episode (the scene's own init except for HFGF)"""
    return CANON_FIXED.get(arm, init)


# ---- extension round 4 (defined 12-10 01:30, after the HFG7 freeze; the HFG7 path is unchanged) ----
# The robustness and sensitivity arms of rounds 1-2 ran on HFE5 (GAP_MIN 10 mm, no gate).  Rebuilt here on HFG7
# (GAP_MIN 3 mm, no-op gate, task scope), each arm changing exactly one thing:
#   R4N<k>  true offset + an error of k cm in a fixed random direction per scene (as HFN<k>); R4N0 = true offset
#   R4C*/R4M*/R4L*  degraded twin, as HFC*/HFM*/HFL*
#   R4S*    one grasp-tracking threshold of HFG7 halved / doubled (lift, w_min, stillness, confirmation steps)
class _Q4(str):
    dn = 0.0
    fid = None
    par = None


def _q4(dn=0.0, fid=None, **par):
    q = _Q4("real")
    q.dn = float(dn)
    q.fid = tuple(fid) if fid else None
    q.par = dict(_G3, **par)
    return q


R4 = {"R4N0": ("truth", _q4(0.0)), "R4N1": ("truth", _q4(0.01)), "R4N2": ("truth", _q4(0.02)),
      "R4N4": ("truth", _q4(0.04)), "R4N8": ("truth", _q4(0.08)),
      "R4C1": ("cd", _q4(fid=TWIN_FID["HFC1"])), "R4C2": ("cd", _q4(fid=TWIN_FID["HFC2"])),
      "R4C4": ("cd", _q4(fid=TWIN_FID["HFC4"])), "R4M1": ("cd", _q4(fid=TWIN_FID["HFM1"])),
      "R4M2": ("cd", _q4(fid=TWIN_FID["HFM2"])), "R4L1": ("cd", _q4(fid=TWIN_FID["HFL1"])),
      "R4L2": ("cd", _q4(fid=TWIN_FID["HFL2"])),
      "R4SL15": ("cd", _q4(LIFT_M=0.015)), "R4SL60": ("cd", _q4(LIFT_M=0.06)),
      "R4SG15": ("cd", _q4(GAP_MIN_M=0.0015)), "R4SG60": ("cd", _q4(GAP_MIN_M=0.006)),
      "R4SS02": ("cd", _q4(GAP_STILL_M=0.00025)), "R4SS10": ("cd", _q4(GAP_STILL_M=0.001)),
      "R4SD1": ("cd", _q4(DROP_MIN_STEPS=1)), "R4SD4": ("cd", _q4(DROP_MIN_STEPS=4))}
for _k, (_src, _q) in R4.items():
    FULL_MODES[_k] = (_src, "phys", "gripr")
    FULL.add(_k)
    QWARM[_k] = _q
    VARIANTS[_k] = ("hidden", True, True, False)
    GATED[_k] = "HFE7"
    SCOPED.add(_k)


# ---- extension round 5 (defined 12-10 22:30, after the HFG7 freeze; the HFG7 path is unchanged) ----
# Appearance gap between the twin's images and the policy's training images (app_gap.py): R5A<k> = HFG7 whose twin
# is rendered with appearance level A<k> (A1 shading, A2 appearance models, A3 camera pipeline, A4 all three).  The
# model part is applied once per Twin (as the twin-fidelity arms), the image part to every twin image the policy
# receives.  R5A4U = R5A4 without the no-op gate (the twin also serves unshifted scenes: cost of the gap alone).
import app_gap as _AG  # noqa: E402

_apply_twin_fid_r4 = apply_twin_fid


def apply_twin_fid(tw, obj, spec):  # noqa: F811  (extends the fidelity kinds by "app"; the others unchanged)
    if spec[0] == "app":
        return "app %s: %s" % (spec[1], _AG.apply_model(tw.sh.env, spec[1]))
    return _apply_twin_fid_r4(tw, obj, spec)


_fc_observe_r4 = FullCanon.observe


def _fc_observe_r5(self):
    sobs, diag = _fc_observe_r4(self)
    spec = getattr(self.qwarm, "fid", None)
    if spec and spec[0] == "app" and "camera" in _AG.LEVELS[spec[1]]:
        k = getattr(self, "_r5_k", 0)
        self._r5_k = k + 1
        for key in ("agentview_image", "robot0_eye_in_hand_image"):
            if key in sobs:
                sobs[key] = _AG.apply_image(np.asarray(sobs[key]), spec[1], step=k)
    return sobs, diag


FullCanon.observe = _fc_observe_r5

R5 = {"R5A1": ("A1", True), "R5A2": ("A2", True), "R5A3": ("A3", True), "R5A4": ("A4", True),
      "R5A4U": ("A4", False)}
for _k, (_lvl, _gated) in R5.items():
    FULL_MODES[_k] = ("cd", "phys", "gripr")
    FULL.add(_k)
    QWARM[_k] = _q4(fid=("app", _lvl))
    VARIANTS[_k] = ("hidden", True, True, False)
    if _gated:
        GATED[_k] = "HFE7"
    SCOPED.add(_k)


# ---- extension round 6 (TW_PLAN 12-11 20:30): arm labels, behaviour from the config (replay_steps / slip_m)
def _r6_clone(src, new):
    for _v in list(globals().values()):
        if isinstance(_v, dict) and src in _v and new not in _v:
            _v[new] = _v[src]
        elif isinstance(_v, set) and src in _v:
            _v.add(new)


for _k in ("RPL7", "SLP7", "SLR7"):
    _r6_clone("HFG7", _k)
