#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TG offline: identification error of the "cd" locator with the goal templates on the dev
# inits (20-29) of every kept tier, after N_WAIT = 10 settle steps as tg_run.  d_est = est(tier) - est(base, same
# init), compared offline with the true offset.  Also the movable destination (plate / bowl).
# usage: J2_ENV python tg_loc_eval.py <cuda> [comma-separated inits]
import json
import os
import sys
from pathlib import Path

ROOT = Path("/path/to/workspace")
os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES=sys.argv[1],
                  LIBERO_CONFIG_PATH=str(ROOT / "J2_SRC/libero_k4_config"), HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(ROOT / "J2_SRC/LIBERO"))
sys.path.insert(0, str(ROOT / "VISION_DEV/V1E/_cf/TG"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

import tg_ident as GI  # noqa: E402  (puts TW on sys.path)
import tg_canon as TC  # noqa: E402

SRC = ROOT / "J2_SRC/LIBERO/libero/libero"
SUITE = ROOT / "VISION_DEV/V1E/_cf/TG/suite"
INITS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(20, 30))
info = json.loads((SUITE / "TG_GOAL_TIERS.json").read_text())
name = "dev" if INITS[0] == 20 else "i%d" % INITS[0]
out = open(ROOT / "VISION_DEV/V1E/_cf/TG/out" / ("TG_LOC_%s.jsonl" % name), "w")
GI.setup()
for stem, (obj, dest) in TC.GOAL.items():
    tiers = [("base", SRC / "bddl_files/libero_goal" / (stem + ".bddl"),
              SRC / "init_files/libero_goal" / (stem + ".pruned_init"), None)]
    for t, r in info.get(stem, {}).get("tiers", {}).items():
        if r["ok"]:
            f = "libero_goal_pos_" + t
            tiers.append((t, SUITE / "bddl_files" / f / (stem + ".bddl"),
                          SUITE / "init_files" / f / (stem + ".pruned_init"), set(r["valid"])))
    for t, bddl, initf, valid in tiers:
        st = torch.load(str(initf), weights_only=False)
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(0)
        for ii in INITS:
            if valid is not None and ii not in valid:
                continue
            env.reset()
            env.set_init_state(np.asarray(st[ii], dtype=np.float64))
            for _ in range(10):
                env.step([0, 0, 0, 0, 0, 0, -1])
            rs = env.env
            row = dict(stem=stem, tier=t, init=ii, obj=obj, dest=dest)
            for k, n in (("obj", obj), ("dest", dest)):
                if n is None:
                    continue
                xy, inf = GI.locate(env, n)
                row["est_" + k] = None if xy is None else [float(v) for v in np.asarray(xy)[:2]]
                row["true_" + k] = [float(v) for v in rs.sim.data.get_body_xpos(rs.objects_dict[n].root_body)[:2]]
                row["n_cand_" + k] = inf.get("n_cand") if isinstance(inf, dict) else None
            out.write(json.dumps(row) + "\n")
            out.flush()
        env.close()
    print(stem, flush=True)
