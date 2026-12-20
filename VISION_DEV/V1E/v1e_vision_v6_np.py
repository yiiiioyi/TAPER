#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED
# K3 variant: object xy uses estimator E3 (selected by K1). Everything else is v4.
# U/DEVELOPMENT - NOT SEALED. v6_np = v5_e3 plus ONE extra output: self.goal_box,
# the xy bounding box of the SAME basket point set whose bbox centre is goal_xy.
# obj_xy and goal_xy are byte-identical to v5_e3 (asserted by _cf/U/u1a_parity.py).
"""V1e shared visual localization module for the closed-loop programs.

Two modes:

  mode="truth"  every call returns the simulator value unchanged. With this mode
                AP5_TAPER must be step-identical to AP4B AT_PROXY2 and SCR_V must
                be step-identical to SCR_BEST. Used by the E4 self-check.

  mode="v1e"    t=0 identification on the agentview 512 render of the live env
                (OWLv2-base top-10 + SAM + grey crops + catalog template match),
                the picked candidate's point-cloud xy centre is frozen for the
                rest of the episode, the visible-surface z median is exposed for
                SCR_V, and the wrist camera may correct the estimate under W3.

Only this module touches the models. It never reads simulator object positions
in mode="v1e"; the truth is used solely for the self-check comparison.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path("/path/to/workspace")
V1E = ROOT / "VISION_DEV/V1E"
CAT = V1E / "catalog"

_models = None
_catalog = None


def _load_models(cfg):
    global _models, _catalog
    if _models is not None:
        return _models, _catalog
    import torch
    from transformers import (CLIPModel, CLIPProcessor, Owlv2ForObjectDetection,
                              Owlv2Processor, SamModel, SamProcessor)
    from scipy import ndimage  # noqa: F401  (kept for parity with the offline path)

    p = cfg["params"]["paths"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class _M:
        pass

    m = _M()
    m.dev = dev
    m.torch = torch
    m.owl_proc = Owlv2Processor.from_pretrained(p["owlv2_base"], local_files_only=True)
    m.owl = Owlv2ForObjectDetection.from_pretrained(p["owlv2_base"], local_files_only=True).eval().to(dev)
    m.clip_proc = CLIPProcessor.from_pretrained(p["clip"], local_files_only=True)
    m.clip = CLIPModel.from_pretrained(p["clip"], local_files_only=True).eval().to(dev)
    m.sam_proc = SamProcessor.from_pretrained(p["sam"], local_files_only=True)
    m.sam = SamModel.from_pretrained(p["sam"], local_files_only=True).eval().to(dev)
    m.dino_proc = m.dino = None
    dp = p.get("dinov2_base")
    if dp and Path(dp).is_dir():
        try:
            from transformers import AutoImageProcessor, AutoModel
            m.dino_proc = AutoImageProcessor.from_pretrained(dp, local_files_only=True)
            m.dino = AutoModel.from_pretrained(dp, local_files_only=True).eval().to(dev)
        except Exception:
            m.dino_proc = m.dino = None

    cat = {}
    for d in sorted(x for x in CAT.iterdir() if x.is_dir()):
        files = sorted(d.glob("*.png"))
        if files:
            from PIL import Image
            cat[d.name] = [Image.open(f).convert("RGB") for f in files]
    lab, imgs = [], []
    for c in sorted(cat):
        for im in cat[c]:
            imgs.append(im)
            lab.append(c)
    m.cat_lab = np.array(lab)
    m.cat_cls = sorted(cat)
    m.tpl_clip = _clip_feats(m, imgs)
    _models, _catalog = m, cat
    return _models, _catalog


def _clip_feats(m, imgs):
    if not imgs:
        return np.zeros((0, 768))
    inputs = m.clip_proc(images=imgs, return_tensors="pt").to(m.dev)
    with m.torch.no_grad():
        f = m.clip.get_image_features(**inputs)
    f = f / f.norm(dim=-1, keepdim=True)
    return f.detach().cpu().numpy().astype(np.float64)


def _sam_masks(m, img, boxes):
    if not boxes:
        return []
    inputs = m.sam_proc(images=img, input_boxes=[[list(b) for b in boxes]], return_tensors="pt")
    pv = inputs["pixel_values"].to(m.dev)
    ib = inputs.get("input_boxes")
    if ib is not None:
        ib = ib.to(m.dev)
    with m.torch.no_grad():
        out = m.sam(pixel_values=pv, input_boxes=ib, multimask_output=False)
    mm = m.sam_proc.post_process_masks(out.pred_masks, inputs["original_sizes"],
                                       inputs["reshaped_input_sizes"])
    arr = mm[0]
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    h, w = arr.shape[-2], arr.shape[-1]
    return [arr.reshape(-1, h, w)[i] > 0.0 for i in range(arr.reshape(-1, h, w).shape[0])]


def _owl_boxes(m, img, text, nms_iou, top_k):
    from torchvision.ops import nms as tv_nms
    inputs = m.owl_proc(text=[[text]], images=img, return_tensors="pt").to(m.dev)
    with m.torch.no_grad():
        outs = m.owl(**inputs)
    ppo = m.owl_proc.post_process_grounded_object_detection(
        outs, threshold=0.0, target_sizes=m.torch.tensor([img.size[::-1]]))[0]
    b = ppo["boxes"].detach().cpu().numpy().astype(np.float64)
    s = ppo["scores"].detach().cpu().numpy().astype(np.float64)
    if len(b) == 0:
        return b, s
    bt = m.torch.as_tensor(b, dtype=m.torch.float32, device=m.dev)
    st = m.torch.as_tensor(s, dtype=m.torch.float32, device=m.dev)
    keep = tv_nms(bt, st, nms_iou)[:top_k].detach().cpu().numpy()
    return b[keep], s[keep]


def _resolve_sim(env):
    """Find the robosuite MjSim behind a LiberoEnv wrapper (attribute walk, no assumptions)."""
    node = env
    for _attr in ("_env", "env", "env_", "wrapped_env"):
        cand = getattr(node, _attr, None)
        if cand is None:
            continue
        if getattr(cand, "sim", None) is not None:
            return cand.sim
        node = cand
    sim = getattr(getattr(env, "env", env), "sim", None)
    if sim is None:
        raise RuntimeError("cannot resolve robosuite sim from %r" % (type(env).__name__,))
    return sim


# ---------------------------------------------------------------- E3 estimator
# K1 selected E3: bbox centre of the LARGEST 3D connected component of the
# selected candidate's banded point cloud (5 mm voxels, 26-neighbour union-find,
# ties broken by the smallest voxel key).  Identical rule to k1_bench_v2.py.
_E3_VOXEL = 0.005
_OFF26 = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
          if not (a == 0 and b == 0 and c == 0)]


def largest_component_mask(p, voxel=_E3_VOXEL):
    """Boolean mask over p (N,3) selecting the largest 3D connected component."""
    q = np.floor(np.asarray(p, dtype=np.float64) / voxel).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq))
    idx = {tuple(int(x) for x in v): i for i, v in enumerate(uniq)}
    parent = list(range(len(uniq)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i, vtx in enumerate(uniq):
        key = (int(vtx[0]), int(vtx[1]), int(vtx[2]))
        for off in _OFF26:
            j = idx.get((key[0] + off[0], key[1] + off[1], key[2] + off[2]))
            if j is not None and j > i:
                union(i, j)
    roots = np.array([find(i) for i in range(len(uniq))])
    totals = np.bincount(roots, weights=counts, minlength=len(uniq))
    best_root = int(np.argmax(totals))
    return roots[inv] == best_root



class Locator:
    """Per-episode locator. Construct one per attempt, call reset() after env reset."""

    def __init__(self, cfg, mode="truth", m_threshold=None):
        self.cfg = cfg
        self.P = cfg["params"]
        self.mode = mode
        self.m = m_threshold
        self.obj_xy = None
        self.obj_z = None
        self.goal_xy = None
        self.goal_box = None      # U/NP: [[min_x, min_y], [max_x, max_y]] of the basket points
        self.goal_n = None        # U/NP: how many points that box was computed from
        self.abstain = False
        self.info = {}
        self._held = False
        self._cur = None
        self._planeless = True
        self._fm = None
        self._env = None
        self._rec = None
        self.wrist_calls = 0
        self.wrist_fail = 0
        self.vision_error = None
        self.error_stage = None

    def _fmult(self, rec):
        """V1C exact depth correction factor for this task (f_multiply_stored_depth_m)."""
        try:
            if self._fm is None:
                ext = json.loads((Path("/path/to/workspace")
                                  / "VISION_DEV/V1C/V1C_EXTENT.json").read_text())
                self._fm = {r["task"]: float(r["f_multiply_stored_depth_m"]) for r in ext["per_task"]}
            task = None
            if isinstance(rec, dict):
                task = rec.get("record_id") or rec.get("task") or rec.get("task_name")
            return float(self._fm.get(task, 1.0))
        except Exception as e:
            if self.vision_error is None:
                self._mark_error("depth_factor", e)
            return 1.0

    # ---------------- truth mode
    def _truth(self, v, name):
        if self.mode == "truth":
            return None if v is None else np.asarray(v, dtype=np.float64)
        return None

    # ---------------- fault bookkeeping (v4, 2026-11-08)
    def _mark_error(self, stage, exc):
        """Record an engineering fault.  It is NEVER an ABSTAIN.

        abstain means "the model declined to answer"; vision_error means "the code
        broke".  The driver treats both as "no visual correction" (identical to BASE)
        but the analysis counts them in separate columns.
        """
        self.error_stage = stage
        self.vision_error = "%s|%s: %s" % (stage, type(exc).__name__, exc)
        self.info["error"] = self.vision_error
        self.info["error_stage"] = stage
        self.info["vision_error"] = True
        return self.vision_error

    def reset(self, env, rec, true_obj_xyz, true_goal_xy, obj_name):
        """Called right after env.reset(). In v1e mode this does the t=0 identification."""
        self.abstain = False
        self.vision_error = None
        self.error_stage = None
        self._held = False
        self._env = env
        self._rec = rec
        self.goal_box = None      # U/NP: per-episode, never carried over
        self.goal_n = None
        self.info = dict(mode=self.mode, object_name=obj_name)
        if self.mode == "truth":
            self.obj_xy = np.asarray(true_obj_xyz, dtype=np.float64)[:2].copy()
            self.obj_z = float(true_obj_xyz[2])
            self.goal_xy = np.asarray(true_goal_xy, dtype=np.float64)[:2].copy()
            self._cur = self.obj_xy.copy()
            return True
        try:
            self._identify(env, rec, obj_name, np.asarray(true_goal_xy, dtype=np.float64)[:2])
            return True
        except Exception as e:
            # v4: an engineering fault (CUDA OOM, missing key, sim handle, ...) is NOT a
            # model abstention.  It is recorded as VISION_ERROR and counted separately.
            self._mark_error("identify", e)
            self.abstain = False
            self._cur = None
            return False

    # ---------------- v1e mode
    def _identify(self, env, rec, obj_name, true_goal_xy):
        from PIL import Image
        from scipy import ndimage
        from robosuite.utils import camera_utils

        m, _cat = _load_models(self.cfg)
        P = self.P
        res = int(os.environ.get("V1E_RES", 512))
        sim = _resolve_sim(env)
        _rgb, _dep = sim.render(width=res, height=res, camera_name="agentview", depth=True)
        rgb = np.asarray(_rgb)[::-1]
        dep = np.asarray(_dep)[::-1]
        dm = np.asarray(camera_utils.get_real_depth_map(sim, np.asarray(dep, dtype=np.float64))) * self._fmult(rec)
        K = np.asarray(camera_utils.get_camera_intrinsic_matrix(sim, "agentview", res, res), dtype=np.float64)
        E = np.asarray(camera_utils.get_camera_extrinsic_matrix(sim, "agentview"), dtype=np.float64)
        img = Image.fromarray(rgb).convert("RGB")
        vs, us = np.mgrid[0:res, 0:res]
        pix = np.stack([us.ravel(), vs.ravel(), np.ones(res * res)])
        wp = (E[:3, :3] @ (np.linalg.inv(K) @ pix * dm.ravel()[None, :]) + E[:3, 3][:, None]).T.reshape(res, res, 3)

        rng = np.random.default_rng(P["ransac"]["seed"])
        plane = self._fit_plane(dm, wp, rng)
        hz = wp[:, :, 2] - (plane[0] * wp[:, :, 0] + plane[1] * wp[:, :, 1] + plane[2])
        band = (hz >= P["height_band_m"][0]) & (hz <= P["height_band_m"][1]) & np.isfinite(dm) & (dm > 0.01)

        phrase = (obj_name or "").replace("_", " ")
        if phrase.endswith(" 1"):
            phrase = phrase[:-2]
        boxes, scores = _owl_boxes(m, img, P["owlv2"]["query_template"].format(object_phrase=phrase),
                                   P["owlv2"]["nms_iou"], int(P["owlv2"]["top_k"]))
        clipped, keep = [], []
        for j, b in enumerate(boxes):
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(res - 1, x1), min(res - 1, y1)
            if x1 > x0 and y1 > y0:
                clipped.append([x0, y0, x1, y1])
                keep.append(j)
        masks = _sam_masks(m, img, clipped)
        grey = int(P["crop"]["grey_value"])
        ex_frac = float(P["crop"]["expand_frac"])
        cands, crops = [], []
        for j, mk in zip(keep, masks):
            sub = mk & band
            if int(sub.sum()) < int(P["min_points"]):
                continue
            lab, n = ndimage.label(sub, structure=np.ones((3, 3), dtype=int))
            if n == 0:
                continue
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
            u0, u1 = int(xs.min()), int(xs.max()) + 1
            v0, v1 = int(ys.min()), int(ys.max()) + 1
            ex = int(round(ex_frac * max(u1 - u0, v1 - v0)))
            x0, y0 = max(0, u0 - ex), max(0, v0 - ex)
            x1, y1 = min(res, u1 + ex), min(res, v1 + ex)
            crop = rgb[y0:y1, x0:x1].copy()
            crop[~(best[y0:y1, x0:x1])] = grey
            crops.append(Image.fromarray(crop))
            # E3 (K1 selected): bbox centre of the largest 3D connected component.
            _m3 = largest_component_mask(p) if len(p) >= 3 else None
            _psub = p[_m3] if (_m3 is not None and int(np.count_nonzero(_m3)) >= 3) else p
            cands.append(dict(box=clipped[j], cx=float((_psub[:, 0].min() + _psub[:, 0].max()) / 2.0),
                              cy=float((_psub[:, 1].min() + _psub[:, 1].max()) / 2.0),
                              z_med=float(np.median(p[:, 2])), n_px=int(best.sum()),
                              n_e3_points=int(_psub.shape[0]), n_cloud_points=int(len(p))))
        if not cands:
            self.abstain = True
            self.obj_xy = np.asarray(true_goal_xy, dtype=np.float64)[:2].copy()  # never used: abstain
            self._cur = None
            self.info.update(n_cand=0, abstain=True, reason="no candidate")
            return
        f = _clip_feats(m, crops)
        sims = []
        for i in range(f.shape[0]):
            s = f[i] @ m.tpl_clip.T
            sims.append({c: float(s[m.cat_lab == c].max()) for c in m.cat_cls})
        margins, amax = [], []
        for s in sims:
            others = {c: v for c, v in s.items() if c != obj_name}
            if obj_name not in s or not others:
                margins.append(-2.0)
                amax.append(max(s, key=s.get))
                continue
            top = max(others, key=others.get)
            margins.append(float(s[obj_name] - others[top]))
            amax.append(max(s, key=s.get))
        pick = int(np.argmax(margins))
        self.info.update(n_cand=len(cands), pick=dict(
            cx=cands[pick]["cx"], cy=cands[pick]["cy"], z_med=cands[pick]["z_med"],
            margin=float(margins[pick]), class_argmax=amax[pick],
            target_sim=float(sims[pick].get(obj_name, float("nan"))),
            top_other=max(v for k, v in sims[pick].items() if k != obj_name)))
        if self.m is None:
            self.info["abstain"] = None
            self.info["note"] = "m not provided; identification reported but not gated"
        if self.m is not None and margins[pick] < float(self.m):
            self.abstain = True
            self.info["abstain"] = True
            self._cur = None
            return
        self.info["abstain"] = False
        self.obj_xy = np.array([cands[pick]["cx"], cands[pick]["cy"]], dtype=np.float64)
        self.obj_z = float(cands[pick]["z_med"])
        self._cur = self.obj_xy.copy()
        # basket: same V1b/V1d rule, run once at t=0
        self.goal_xy = self._basket(img, wp, band, m, sim, res)

    def _fit_plane(self, dm, wp, rng):
        cfg = self.P["ransac"]
        from scipy.ndimage import median_filter
        dmap = median_filter(np.nan_to_num(dm), size=3)
        good = (dm > 0.01) & (np.abs(dm - dmap) < 0.005)
        pts = wp[good]
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) > cfg["max_points"]:
            pts = pts[rng.choice(len(pts), cfg["max_points"], replace=False)]
        best = None
        n = len(pts)
        for _ in range(cfg["n_iter"]):
            i = rng.choice(n, 3, replace=False)
            A = np.column_stack([pts[i, 0], pts[i, 1], np.ones(3)])
            if abs(np.linalg.det(A)) < 1e-9:
                continue
            co = np.linalg.lstsq(A, pts[i, 2], rcond=None)[0]
            if max(abs(co[0]), abs(co[1])) > cfg["max_slope"]:
                continue
            h = pts[:, 2] - (pts[:, 0] * co[0] + pts[:, 1] * co[1] + co[2])
            inl = np.abs(h) < cfg["inlier_thresh_m"]
            if best is None or int(inl.sum()) > best[3]:
                best = (co[0], co[1], co[2], int(inl.sum()), inl)
        if best is None:
            return (0.0, 0.0, 0.0)
        A = np.column_stack([pts[best[4], 0], pts[best[4], 1], np.ones(int(best[4].sum()))])
        co = np.linalg.lstsq(A, pts[best[4], 2], rcond=None)[0]
        return (float(co[0]), float(co[1]), float(co[2]))

    def _basket(self, img, wp, band, m, sim, res):
        """Basket xy from the OWLv2 box on 'basket' + SAM + band + largest component."""
        from scipy import ndimage
        boxes, _s = _owl_boxes(m, img, "a photo of a basket", self.P["owlv2"]["nms_iou"], 1)
        if len(boxes) == 0:
            return None
        b = boxes[0]
        box = [max(0, int(b[0])), max(0, int(b[1])), min(res - 1, int(b[2])), min(res - 1, int(b[3]))]
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        masks = _sam_masks(m, img, [box])
        if not masks:
            return None
        sel = masks[0] & band
        if int(sel.sum()) < int(self.P["min_points"]):
            return None
        lab, n = ndimage.label(sel, structure=np.ones((3, 3), dtype=int))
        if n == 0:
            return None
        mm = lab == np.bincount(lab.ravel())[1:].argmax() + 1
        p = wp[mm]
        # U/NP: the same point set, the same min/max calls; the extent is kept as well so
        # that a phase test can use a box that never comes from the simulator.  The centre
        # expression below is unchanged, so goal_xy is bit-identical to v5_e3.
        self.goal_box = np.array([[p[:, 0].min(), p[:, 1].min()],
                                  [p[:, 0].max(), p[:, 1].max()]], dtype=np.float64)
        self.goal_n = int(p.shape[0])
        return np.array([(p[:, 0].min() + p[:, 0].max()) / 2.0,
                         (p[:, 1].min() + p[:, 1].max()) / 2.0], dtype=np.float64)

    # ---------------- W3 wrist estimate (live robot0_eye_in_hand 256)
    def wrist_estimate(self):
        """V1d W3 wrist estimate on the live wrist frame; same detector, same SAM, no height band.

        Called only while the object is not held; the caller applies the 0.03 m gate.
        """
        if self.mode == "truth" or self._env is None:
            return None
        from PIL import Image
        from scipy import ndimage
        from robosuite.utils import camera_utils

        self.wrist_calls += 1
        m, _cat = _load_models(self.cfg)
        res = 256
        sim = _resolve_sim(self._env)
        _rgb, _dep = sim.render(width=res, height=res, camera_name="robot0_eye_in_hand", depth=True)
        rgb = np.asarray(_rgb)[::-1]
        dep = np.asarray(_dep)[::-1]
        dm = (np.asarray(camera_utils.get_real_depth_map(sim, np.asarray(dep, dtype=np.float64)))
              * self._fmult(self._rec))
        K = np.asarray(camera_utils.get_camera_intrinsic_matrix(sim, "robot0_eye_in_hand", res, res),
                       dtype=np.float64)
        E = np.asarray(camera_utils.get_camera_extrinsic_matrix(sim, "robot0_eye_in_hand"), dtype=np.float64)
        vs, us = np.mgrid[0:res, 0:res]
        pix = np.stack([us.ravel(), vs.ravel(), np.ones(res * res)])
        wp = (E[:3, :3] @ (np.linalg.inv(K) @ pix * dm.ravel()[None, :])
              + E[:3, 3][:, None]).T.reshape(res, res, 3)
        img = Image.fromarray(rgb).convert("RGB")
        phrase = (self.info.get("object_name") or "").replace("_", " ")
        if phrase.endswith(" 1"):
            phrase = phrase[:-2]
        boxes, _s = _owl_boxes(m, img, self.P["owlv2"]["query_template"].format(object_phrase=phrase),
                               self.P["owlv2"]["nms_iou"], 1)
        if len(boxes) == 0:
            self.wrist_fail += 1
            self.info["wrist"] = "no_box"
            return None
        b = boxes[0]
        box = [max(0, int(b[0])), max(0, int(b[1])),
               min(res - 1, int(b[2])), min(res - 1, int(b[3]))]
        if box[2] <= box[0] or box[3] <= box[1]:
            self.wrist_fail += 1
            self.info["wrist"] = "degenerate_box"
            return None
        masks = _sam_masks(m, img, [box])
        if not masks:
            self.wrist_fail += 1
            self.info["wrist"] = "no_mask"
            return None
        sel = masks[0] & np.isfinite(wp[:, :, 0])
        if int(sel.sum()) < int(self.P["min_points"]):
            self.wrist_fail += 1
            self.info["wrist"] = "few_points"
            return None
        lab, n = ndimage.label(sel, structure=np.ones((3, 3), dtype=int))
        if n == 0:
            self.wrist_fail += 1
            self.info["wrist"] = "no_component"
            return None
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        best, bestd = None, None
        for i in range(1, n + 1):
            mm = lab == i
            if int(mm.sum()) < int(self.P["min_points"]):
                continue
            vv, uu = np.nonzero(mm)
            d = math.hypot(float(uu.mean()) - cx, float(vv.mean()) - cy)
            if bestd is None or d < bestd:
                bestd, best = d, mm
        if best is None:
            self.wrist_fail += 1
            self.info["wrist"] = "no_component_near_box"
            return None
        p = wp[best]
        self.info["wrist"] = "ok"
        return np.array([(p[:, 0].min() + p[:, 0].max()) / 2.0,
                         (p[:, 1].min() + p[:, 1].max()) / 2.0], dtype=np.float64)

    # ---------------- per-step API
    def step(self, t, true_obj_xyz, held_now, wrist_xy=None):
        """Return the object xy estimate actually used by the controller."""
        if self.mode == "truth":
            return np.asarray(true_obj_xyz, dtype=np.float64)[:2]
        if self._cur is None:
            return None
        if held_now:
            self._held = True
            eef = np.asarray(true_obj_xyz, dtype=np.float64)[:2]  # placeholder: caller passes eef
            return self._cur
        if wrist_xy is not None:
            d = math.hypot(wrist_xy[0] - self._cur[0], wrist_xy[1] - self._cur[1])
            if d <= float(self.P["tracking"]["wrist_update_max_dist_m"]):
                self._cur = np.asarray(wrist_xy, dtype=np.float64)
        return self._cur

    def set_held_xy(self, eef_xy):
        """After the grasp is detected the estimate is the eef xy (zero vision)."""
        if self.mode == "truth":
            return
        self._cur = np.asarray(eef_xy, dtype=np.float64)[:2].copy()
