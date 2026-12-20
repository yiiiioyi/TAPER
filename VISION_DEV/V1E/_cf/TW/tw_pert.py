# DEVELOPMENT - NOT SEALED.  Additional experiment "non-translation perturbations": changes applied to the REAL
# scene right after set_init_state (before the settle steps); the twin is never told (it keeps the nominal camera,
# lighting and object orientation).  Enabled by "pert" in a TW OFT config; absent -> nothing changes.
#   {"kind": "rot", "deg": 45}            target object turned about the world z axis (yaw)
#   {"kind": "light", "scale": 0.4}       every scene light's diffuse + ambient scaled
#   {"kind": "cam", "dx": 0.02, "dy": 0.0, "dz": 0.0, "deg": 2.0}   agentview camera moved and turned about world z
#   {"kind": "dst", "dx": 0.10, "dy": 0.0}   destination (basket) moved in the table plane (12-07 r3); the record
#                                            keeps the requested and the settled displacement of every free object
# Model edits are absolute (relative to the values first seen for that model), so they never accumulate over episodes.
import numpy as np

_ORIG = {}


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qz(deg):
    t = np.deg2rad(deg) / 2.0
    return np.array([np.cos(t), 0.0, 0.0, np.sin(t)])


def _orig(sim, key, arr):
    k = (id(sim.model), key)
    if k not in _ORIG:
        _ORIG[k] = np.array(arr, dtype=np.float64).copy()
    return _ORIG[k]


def apply(env, spec, obj, basket=None):
    """Apply spec to the real env (LIBERO OffScreenRenderEnv); returns a small dict for the episode record."""
    if not spec:
        return None
    sim = env.sim
    m = sim.model
    kind = spec["kind"]
    if kind == "dst":
        rs = env.env
        jn = rs.objects_dict[basket].joints[0]
        a, _ = m.get_joint_qpos_addr(jn)
        sim.data.qpos[a] += float(spec.get("dx", 0.0))
        sim.data.qpos[a + 1] += float(spec.get("dy", 0.0))
        sim.forward()
        return dict(kind=kind, dx=float(spec.get("dx", 0.0)), dy=float(spec.get("dy", 0.0)), basket=basket)
    if kind == "rot":
        rs = env.env
        jn = rs.objects_dict[obj].joints[0]
        a, _ = m.get_joint_qpos_addr(jn)
        q = np.array(sim.data.qpos[a + 3:a + 7], dtype=np.float64)
        sim.data.qpos[a + 3:a + 7] = _qmul(_qz(spec["deg"]), q)
        sim.forward()
        return dict(kind=kind, deg=spec["deg"])
    if kind == "light":
        s = float(spec["scale"])
        m.light_diffuse[:] = _orig(sim, "ld", m.light_diffuse) * s
        m.light_ambient[:] = _orig(sim, "la", m.light_ambient) * s
        sim.forward()
        return dict(kind=kind, scale=s, n_light=int(m.nlight))
    if kind == "cam":
        cid = m.camera_name2id("agentview")
        p0 = _orig(sim, "cp", m.cam_pos[cid])
        q0 = _orig(sim, "cq", m.cam_quat[cid])
        m.cam_pos[cid] = p0 + np.array([spec.get("dx", 0.0), spec.get("dy", 0.0), spec.get("dz", 0.0)])
        m.cam_quat[cid] = _qmul(_qz(spec.get("deg", 0.0)), q0)
        sim.forward()
        return dict(kind=kind, d=[spec.get("dx", 0.0), spec.get("dy", 0.0), spec.get("dz", 0.0)], deg=spec.get("deg", 0.0))
    raise ValueError("unknown pert %r" % kind)
