# DEVELOPMENT - NOT SEALED.  Appearance gap between the twin's images and the policy's training images (evaluation
# round 5, TW_PLAN 12-10).  The twin renders with the simulator that produced the training images; here the twin's
# images are made to differ from them, as a twin built for a real robot would.  Only the twin (shadow model and its
# rendered images) is altered; the real scene, the estimator and the executed actions are untouched.
#   A1 shading : no shadows, no reflections, matte surfaces, flatter light (a different shading model)
#   A2 models  : background surfaces (floor, table, walls) drawn with another texture, every object with its own
#                fixed colour error, robot recoloured (appearance models that differ from the training scene)
#   A3 camera  : image pipeline of another camera: gamma, white balance, blur, sensor noise, JPEG compression
#   A4 all     : A1 + A2 + A3
import io

import numpy as np

LEVELS = {"A1": ("shade",), "A2": ("models",), "A3": ("camera",), "A4": ("shade", "models", "camera")}
ROBOT_PREFIX = ("robot0_", "gripper0_", "mount0_")


def _texid(m):
    return m.mat_texid


def snapshot(m):
    return dict(texid=np.array(_texid(m)), rgba=np.array(m.mat_rgba), refl=np.array(m.mat_reflectance),
                spec=np.array(m.mat_specular), shin=np.array(m.mat_shininess),
                cast=np.array(m.light_castshadow), hd=np.array(m.vis.headlight.diffuse),
                ha=np.array(m.vis.headlight.ambient), hs=np.array(m.vis.headlight.specular))


def restore(m, s):
    _texid(m)[:] = s["texid"]
    m.mat_rgba[:] = s["rgba"]
    m.mat_reflectance[:] = s["refl"]
    m.mat_specular[:] = s["spec"]
    m.mat_shininess[:] = s["shin"]
    m.light_castshadow[:] = s["cast"]
    m.vis.headlight.diffuse[:] = s["hd"]
    m.vis.headlight.ambient[:] = s["ha"]
    m.vis.headlight.specular[:] = s["hs"]


def _groups(rs):
    """material ids of the objects (per object), of the robot, and of the background"""
    import mujoco
    m = rs.sim.model._model
    roots = {n: int(rs.sim.model.body_name2id(o.root_body)) for n, o in rs.objects_dict.items()}
    root_of = np.asarray(m.body_rootid)[np.asarray(m.geom_bodyid)]
    obj = {n: sorted({int(m.geom_matid[g]) for g in range(m.ngeom) if root_of[g] == r and m.geom_matid[g] >= 0})
           for n, r in roots.items()}
    used = set().union(*obj.values()) if obj else set()
    robot, bg = set(), set()
    for g in range(m.ngeom):
        mid = int(m.geom_matid[g])
        if mid < 0 or mid in used:
            continue
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        (robot if bname.startswith(ROBOT_PREFIX) else bg).add(mid)
    return obj, sorted(robot - used), sorted(bg - used - robot)


def apply_model(rs, level):
    """alter the model of env rs for the model-side parts of level; returns a description"""
    m = rs.sim.model._model
    parts = LEVELS[level]
    out = []
    if "shade" in parts:
        m.light_castshadow[:] = 0
        m.mat_reflectance[:] = 0.0
        m.mat_specular[:] = 0.1
        m.mat_shininess[:] = 0.1
        m.vis.headlight.ambient[:] = np.clip(np.asarray(m.vis.headlight.ambient) + 0.25, 0.0, 1.0)
        m.vis.headlight.diffuse[:] = np.clip(np.asarray(m.vis.headlight.diffuse) * 0.6, 0.0, 1.0)
        m.vis.headlight.specular[:] = 0.0
        m.light_diffuse[:] = np.clip(m.light_diffuse * 0.7, 0.0, 1.0)
        m.light_specular[:] = 0.0
        out.append("shade: shadows/reflections off, matte, headlight ambient +0.25 / diffuse x0.6, lights x0.7")
    if "models" in parts:
        obj, robot, bg = _groups(rs)
        rng = np.random.default_rng(20261210)
        tex = _texid(m)
        # background: each textured background material takes the texture of the next textured background material
        tb = [i for i in bg if (tex[i] >= 0).any()] if tex.ndim == 2 else [i for i in bg if tex[i] >= 0]
        if len(tb) >= 2:
            old = np.array(tex[tb])
            for k, i in enumerate(tb):
                tex[i] = old[(k + 1) % len(tb)]
        for i in bg:
            m.mat_rgba[i][:3] = np.clip(m.mat_rgba[i][:3] * rng.uniform(0.7, 1.3, 3), 0.0, 1.0)
        for n in sorted(obj):
            f = rng.uniform(0.75, 1.25, 3)
            for i in obj[n]:
                m.mat_rgba[i][:3] = np.clip(m.mat_rgba[i][:3] * f, 0.0, 1.0)
        f = rng.uniform(0.75, 1.25, 3)
        for i in robot:
            m.mat_rgba[i][:3] = np.clip(m.mat_rgba[i][:3] * f, 0.0, 1.0)
        out.append("models: %d background textures rotated, %d background / %d object (%d objects) / %d robot "
                   "materials recoloured" % (len(tb), len(bg), sum(len(v) for v in obj.values()), len(obj), len(robot)))
    return "; ".join(out) if out else "no model change"


def _blur(x, s=0.8):
    r = 2
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    p = np.pad(x, ((r, r), (r, r), (0, 0)), mode="edge")
    y = sum(k[i] * p[i:i + x.shape[0], r:r + x.shape[1]] for i in range(2 * r + 1))
    p = np.pad(y, ((0, 0), (r, r), (0, 0)), mode="edge")
    return sum(k[i] * p[:, i:i + x.shape[1]] for i in range(2 * r + 1))


def apply_image(img, level, step=0):
    """image pipeline of another camera (A3, A4); identity for the other levels"""
    if "camera" not in LEVELS[level]:
        return img
    from PIL import Image
    x = np.asarray(img, dtype=np.float64) / 255.0
    x = x ** 0.85                                   # gamma
    x = x * np.array([1.06, 1.0, 0.90])             # white balance
    x = _blur(x, 0.8)                               # optics
    rng = np.random.default_rng(1000003 * (step + 1))
    x = x + rng.normal(0.0, 0.02, x.shape)          # sensor noise
    x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, format="JPEG", quality=60)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.uint8)
