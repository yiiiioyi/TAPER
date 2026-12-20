#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  Target identification "CD": V1E candidate generation unchanged (OWLv2-base top-10 for the
# target phrase, SAM, table-height band, E3 centre), the target candidate is the one with the largest
#   margin_CLIP + margin_DINOv2,   margin_X = sim_X(candidate, target class) - max over other classes sim_X(candidate, .)
# (V1E uses margin_CLIP alone; DINOv2-base is V1E's pre-registered secondary backbone, same catalog templates).
# Offline on the development frames: target offset error > 2 cm in 10/382 scenes (V1E: 22/382), tw_loc_assign.py.
import math
from pathlib import Path

import numpy as np

V1E = Path("/path/to/workspace/VISION_DEV/V1E")
_S = {}


def _models(VV, vcfg):
    if "m" not in _S:
        import torch
        from PIL import Image
        m, _cat = VV._load_models(vcfg)
        _S["m"] = m

        def dino(imgs):
            out = []
            for i in range(0, len(imgs), 32):
                inp = m.dino_proc(images=imgs[i:i + 32], return_tensors="pt").to(m.dev)
                with torch.no_grad():
                    f = m.dino(**inp).pooler_output
                out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
            return np.concatenate(out)
        _S["dino"] = dino
        imgs = []
        for c in m.cat_cls:
            imgs += [Image.open(f).convert("RGB") for f in sorted((V1E / "catalog" / c).glob("*.png"))]
        _S["tpl_dino"] = dino(imgs)
        if _S["tpl_dino"].shape[0] != len(m.cat_lab):
            raise RuntimeError("catalog order mismatch")
    return _S["m"]


def frame(sim, fmult, res=512):
    """agentview RGB + metric depth + camera matrices, exactly as V1E renders them."""
    from robosuite.utils import camera_utils
    # the first render after another env (the shadow twin) made its GL context current can return a stale
    # buffer (depth outside [0, 1]); render again until it is valid
    sim.render(width=res, height=res, camera_name="agentview", depth=True)      # flush
    for _ in range(3):
        rgb, dep = sim.render(width=res, height=res, camera_name="agentview", depth=True)
        dep = np.asarray(dep)
        if np.all(dep >= 0.0) and np.all(dep <= 1.0):
            break
    rgb = np.asarray(rgb)[::-1]
    dep = dep[::-1]
    dm = np.asarray(camera_utils.get_real_depth_map(sim, np.asarray(dep, dtype=np.float64))) * fmult
    K = np.asarray(camera_utils.get_camera_intrinsic_matrix(sim, "agentview", res, res), dtype=np.float64)
    E = np.asarray(camera_utils.get_camera_extrinsic_matrix(sim, "agentview"), dtype=np.float64)
    return rgb, dm, K, E


def identify(VV, vcfg, rgb, dm, K, E, obj_name):
    """Returns (xy or None, info)."""
    from PIL import Image
    from scipy import ndimage
    m = _models(VV, vcfg)
    P = vcfg["params"]
    loc = VV.Locator(vcfg, mode="v1e")
    res = rgb.shape[0]
    img = Image.fromarray(rgb).convert("RGB")
    vs, us = np.mgrid[0:res, 0:res]
    pix = np.stack([us.ravel(), vs.ravel(), np.ones(res * res)])
    wp = (E[:3, :3] @ (np.linalg.inv(K) @ pix * dm.ravel()[None, :]) + E[:3, 3][:, None]).T.reshape(res, res, 3)
    plane = loc._fit_plane(dm, wp, np.random.default_rng(P["ransac"]["seed"]))
    hz = wp[:, :, 2] - (plane[0] * wp[:, :, 0] + plane[1] * wp[:, :, 1] + plane[2])
    band = (hz >= P["height_band_m"][0]) & (hz <= P["height_band_m"][1]) & np.isfinite(dm) & (dm > 0.01)
    ph = obj_name.replace("_", " ")
    ph = ph[:-2] if ph.endswith(" 1") else ph
    boxes, _s = VV._owl_boxes(m, img, P["owlv2"]["query_template"].format(object_phrase=ph),
                              P["owlv2"]["nms_iou"], int(P["owlv2"]["top_k"]))
    clipped, keep = [], []
    for j, b in enumerate(boxes):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(res - 1, x1), min(res - 1, y1)
        if x1 > x0 and y1 > y0:
            clipped.append([x0, y0, x1, y1])
            keep.append(j)
    masks = VV._sam_masks(m, img, clipped)
    grey, ex_frac = int(P["crop"]["grey_value"]), float(P["crop"]["expand_frac"])
    cands, crops = [], []
    for j, mk in zip(keep, masks):
        sub = mk & band
        if int(sub.sum()) < int(P["min_points"]):
            continue
        lab, n = ndimage.label(sub, structure=np.ones((3, 3), dtype=int))
        cx, cy = (clipped[j][0] + clipped[j][2]) / 2.0, (clipped[j][1] + clipped[j][3]) / 2.0
        best, bestd = None, None
        for i in range(1, n + 1):
            mm = lab == i
            if int(mm.sum()) < int(P["min_points"]):
                continue
            vv, uu = np.nonzero(mm)
            d = math.hypot(float(uu.mean()) - cx, float(vv.mean()) - cy)
            if bestd is None or d < bestd:
                bestd, best = d, mm
        if best is None:
            continue
        p = wp[best]
        ys, xs = np.nonzero(best)
        u0, u1, v0, v1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        ex = int(round(ex_frac * max(u1 - u0, v1 - v0)))
        x0, y0, x1, y1 = max(0, u0 - ex), max(0, v0 - ex), min(res, u1 + ex), min(res, v1 + ex)
        crop = rgb[y0:y1, x0:x1].copy()
        crop[~(best[y0:y1, x0:x1])] = grey
        crops.append(Image.fromarray(crop))
        m3 = VV.largest_component_mask(p) if len(p) >= 3 else None
        ps = p[m3] if (m3 is not None and int(np.count_nonzero(m3)) >= 3) else p
        cands.append([float((ps[:, 0].min() + ps[:, 0].max()) / 2.0), float((ps[:, 1].min() + ps[:, 1].max()) / 2.0)])
    if not cands:
        return None, dict(n_cand=0)
    fc = VV._clip_feats(m, crops)
    fd = _S["dino"](crops)
    cls = list(m.cat_cls)
    ti = cls.index(obj_name)
    score = []
    for i in range(len(cands)):
        sc = fc[i] @ m.tpl_clip.T
        sd = fd[i] @ _S["tpl_dino"].T
        c = np.array([float(sc[m.cat_lab == k].max()) for k in cls])
        d = np.array([float(sd[m.cat_lab == k].max()) for k in cls])
        mc = c[ti] - np.max(np.delete(c, ti))
        md = d[ti] - np.max(np.delete(d, ti))
        score.append((mc + md, mc, md))
    k = int(np.argmax([s[0] for s in score]))
    return np.asarray(cands[k]), dict(n_cand=len(cands), margin_cd=score[k][0], margin_clip=score[k][1],
                                      margin_dino=score[k][2])
