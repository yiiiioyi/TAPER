# DEVELOPMENT - NOT SEALED.  TG: the frozen "cd" identification (TW/tw_ident.py, unchanged code path) pointed at the
# libero_goal template library (catalog_goal, built by tg_catalog.py from pristine inits 0-2).  Only the template
# set changes; candidate generation, height band, margins and thresholds are V1E / tw_ident as frozen.
import json
import sys
from pathlib import Path

import numpy as np

V1E = Path("/path/to/workspace/VISION_DEV/V1E")
CAT_GOAL = V1E / "_cf/TG/catalog_goal"
for _p in (str(V1E), str(V1E / "_cf/TW")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import canon_twin as CT  # noqa: E402
import tw_ident as TI  # noqa: E402

_VV = {}


def setup():
    """Load V1E with the goal catalog and pre-fill tw_ident's model cache; returns (VV, vcfg)."""
    if "VV" in _VV:
        return _VV["VV"], _VV["cfg"]
    CT.owl_compat()
    import v1e_vision_v6_np as VV
    CT.v1e_unit_depth(VV)                    # J2 LIBERO renders metric depth
    VV.CAT = CAT_GOAL
    vcfg = json.loads((V1E / "v1e_config.json").read_text())
    m, _cat = VV._load_models(vcfg)
    import torch
    from PIL import Image

    def dino(imgs):
        out = []
        for i in range(0, len(imgs), 32):
            inp = m.dino_proc(images=imgs[i:i + 32], return_tensors="pt").to(m.dev)
            with torch.no_grad():
                f = m.dino(**inp).pooler_output
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(out)

    imgs = []
    for c in m.cat_cls:
        imgs += [Image.open(f).convert("RGB") for f in sorted((CAT_GOAL / c).glob("*.png"))]
    TI._S["m"] = m
    TI._S["dino"] = dino
    TI._S["tpl_dino"] = dino(imgs)
    assert TI._S["tpl_dino"].shape[0] == len(m.cat_lab)
    _VV.update(VV=VV, cfg=vcfg)
    return VV, vcfg


def locate(env, name):
    """xy of object `name` in the current real agentview frame (None if not found), plus the identification info."""
    VV, vcfg = setup()
    return TI.identify(VV, vcfg, *TI.frame(env.env.sim, 1.0), name)
