#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  Bad-scene scan with the rule fixed on the development set (TW_PLAN finding 8):
# a scene is bad when, at the first inference (reset, set_init_state, 10 dummy steps, as the runners do), the target
# object's xy is more than 3 cm from its nominal xy in the init state (out/TW_NOMINAL.json).  No policy is run.
# Output: out/TW_BADSCAN_<name>.jsonl (every scene) and out/TW_BAD_SCENES_<name>.json (the bad ones).
# usage: MUJOCO_GL=egl J2_ENV/bin/python tw_badscan.py <name> <tiers comma> <inits comma>
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/path/to/workspace")
TW = ROOT / "VISION_DEV/V1E/_cf/TW"
LIB = ROOT / "J2_SRC/LIBERO"
PRO = Path("/path/to/deps/"
           "external_benchmarks/LIBERO-PRO-runtime/libero/libero")
for k, v in (("MUJOCO_GL", "egl"), ("PYOPENGL_PLATFORM", "egl"),
             ("LIBERO_CONFIG_PATH", str(ROOT / "J2_SRC/libero_k4_config"))):
    os.environ.setdefault(k, v)
sys.path.insert(0, str(LIB))
import torch  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

THR_M = 0.03
name, tiers, inits = sys.argv[1], sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")]
nom = json.loads((TW / "out/TW_NOMINAL.json").read_text())
suite = benchmark.get_benchmark_dict()["libero_object"]()
fo = open(TW / ("out/TW_BADSCAN_%s.jsonl" % name), "w")
bad = []
for tier in tiers:
    for ti in range(suite.n_tasks):
        nt = nom.get("%d|%s" % (ti, tier), {})
        if nt.get("broken") or not nt.get("rows"):
            continue
        rows = {r["init"]: r for r in nt["rows"]}
        stem = Path(suite.get_task(ti).bddl_file).stem
        folder = "libero_object" if tier == "base" else "libero_object_temp_" + tier
        st = torch.load(str(PRO / "init_files" / folder / (stem + ".pruned_init")), map_location="cpu")
        env = OffScreenRenderEnv(bddl_file_name=str(PRO / "bddl_files" / folder / (stem + ".bddl")),
                                 camera_heights=64, camera_widths=64)
        env.seed(0)
        for ii in inits:
            if ii >= len(st) or ii not in rows:
                continue
            env.reset()
            env.set_init_state(np.asarray(st[ii], dtype=np.float64))
            for _ in range(10):
                env.step([0, 0, 0, 0, 0, 0, -1])
            rs = env.env
            o = rs.sim.data.get_body_xpos(rs.objects_dict[nt["obj_name"]].root_body)[:2].copy()
            dev = float(np.linalg.norm(o - np.asarray(rows[ii]["obj"][:2])))
            fo.write(json.dumps(dict(tier=tier, task=ti, init=ii, obj_xy=o.tolist(), dev_m=dev)) + "\n")
            if dev > THR_M:
                bad.append([tier, ti, ii])
            print("SCAN", tier, ti, ii, "dev %.4f" % dev, flush=True)
        env.close()
fo.close()
(TW / ("out/TW_BAD_SCENES_%s.json" % name)).write_text(json.dumps(bad))
print("SCAN_DONE", len(bad))
