#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TG: appearance templates of the libero_goal movable objects for the "cd" identification
# (same recipe as V1E e1_catalog.py: pristine scenes, init 0/1/2 of every task, agentview 512 at t=0, object cut out
# and everything else painted grey 128).  The object mask comes from a second render with that object made
# invisible (pixel difference), so no segmentation renderer is needed; it is used ONLY to build the library.
# Inits 0-2 are outside dev (20-29) and test (40-49).
# usage: J2_ENV python tg_catalog.py <cuda>
import json, os, sys
from pathlib import Path
ROOT = Path("/path/to/workspace")
os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES=sys.argv[1],
                  LIBERO_CONFIG_PATH=str(ROOT / "J2_SRC/libero_k4_config"))
sys.path.insert(0, str(ROOT / "J2_SRC/LIBERO")); sys.path.insert(0, str(ROOT / "VISION_DEV/V1E/_cf/TW"))
import numpy as np, torch
from PIL import Image
from libero.libero.envs import OffScreenRenderEnv
import tw_ident as TI
SRC = ROOT / "J2_SRC/LIBERO/libero/libero"
OUT = ROOT / "VISION_DEV/V1E/_cf/TG/catalog_goal"
MOV = ("akita_black_bowl_1", "plate_1", "wine_bottle_1", "cream_cheese_1")
RES, GREY, EXPAND = 512, 128, 0.0
idx = []
for bddl in sorted((SRC / "bddl_files/libero_goal").glob("*.bddl")):
    stem = bddl.stem
    states = torch.load(str(SRC / "init_files/libero_goal" / (stem + ".pruned_init")), weights_only=False)
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(0)
    for ii in (0, 1, 2):
        env.reset(); env.set_init_state(np.asarray(states[ii], dtype=np.float64))
        rs = env.env; sim = rs.sim; m = sim.model._model
        rgb, _dm, _K, _E = TI.frame(sim, 1.0, RES)
        root = {n: int(sim.model.body_name2id(o.root_body)) for n, o in rs.objects_dict.items()}
        gb = np.asarray(m.body_rootid)[np.asarray(m.geom_bodyid)]
        for n in MOV:
            if n not in root:
                continue
            g = np.nonzero(gb == root[n])[0]
            keep = m.geom_rgba[g].copy(); kmat = m.geom_matid[g].copy()
            m.geom_rgba[g, 3] = 0.0; m.geom_matid[g] = -1
            hid, _a, _b, _c = TI.frame(sim, 1.0, RES)
            m.geom_rgba[g] = keep; m.geom_matid[g] = kmat
            mk = np.abs(rgb.astype(int) - hid.astype(int)).sum(-1) > 12
            if mk.sum() < 30:
                continue
            ys, xs = np.nonzero(mk)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            crop = rgb[y0:y1, x0:x1].copy(); crop[~mk[y0:y1, x0:x1]] = GREY
            d = OUT / n; d.mkdir(parents=True, exist_ok=True)
            f = d / ("%s__init%d.png" % (stem, ii)); Image.fromarray(crop).save(f)
            idx.append(dict(cls=n, file=str(f.relative_to(OUT)), task=stem, init=ii, bbox=[int(x0), int(y0), int(x1), int(y1)],
                            n_px=int(mk.sum()), res=RES, camera="agentview", scene="pristine libero_goal", seg_src="hide_diff"))
    env.close()
    print(stem, flush=True)
(OUT / "CATALOG_INDEX.jsonl").write_text("".join(json.dumps(r) + "\n" for r in idx))
print({c: sum(1 for r in idx if r["cls"] == c) for c in MOV})
