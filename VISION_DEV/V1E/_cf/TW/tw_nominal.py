#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TW W0-1: target-object xy per (tier, task, init), read straight from the
# LIBERO-PRO init states (set_init_state + forward, no stepping).  CPU only.
# usage: MUJOCO_GL=egl J2_ENV/bin/python tw_nominal.py <out.json>
import json, os, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path("/path/to/workspace")
LIB = ROOT / "J2_SRC/LIBERO"
PRO = Path("/path/to/deps/external_benchmarks/LIBERO-PRO-runtime/libero/libero")
sys.path.insert(0, str(LIB))
os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / "J2_SRC/libero_k4_config"))
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

TIERS = ["base", "x0.2", "x0.4", "y0.2", "y0.4", "x0.5", "y0.1", "y0.3", "y0.5"]
suite = benchmark.get_benchmark_dict()["libero_object"]()
out = {}
for ti in range(suite.n_tasks):
    task = suite.get_task(ti)
    stem = Path(task.bddl_file).stem
    for tier in TIERS:
        folder = "libero_object" if tier == "base" else "libero_object_temp_" + tier
        bddl = PRO / "bddl_files" / folder / (stem + ".bddl")
        initf = PRO / "init_files" / folder / (stem + ".pruned_init")
        if not bddl.exists() or not initf.exists():
            out["%d|%s" % (ti, tier)] = dict(missing=True)
            continue
        txt = bddl.read_text(errors="replace")
        names = txt.split("(:obj_of_interest")[1].split(")")[0].split()
        obj, basket = names[0], names[1]
        states = torch.load(str(initf), map_location="cpu")
        try:
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=64, camera_widths=64)
        except AssertionError as e:
            out["%d|%s" % (ti, tier)] = dict(broken=True, error=repr(e))
            print("TW_NOM_BROKEN", ti, tier, flush=True)
            continue
        env.seed(0)
        env.reset()
        rs = env.env
        ob = rs.objects_dict[obj].root_body
        bk = rs.objects_dict[basket].root_body
        rows = []
        for i in range(int(states.shape[0])):
            env.set_init_state(np.asarray(states[i], dtype=np.float64))
            o = rs.sim.data.get_body_xpos(ob).copy()
            b = rs.sim.data.get_body_xpos(bk).copy()
            rows.append(dict(init=i, obj=[round(float(v), 5) for v in o], basket=[round(float(v), 5) for v in b]))
        nq = int(rs.sim.model.nq)
        env.close()
        out["%d|%s" % (ti, tier)] = dict(task=ti, stem=stem, tier=tier, obj_name=obj, basket_name=basket,
                                          nq=nq, rows=rows)
        print("TW_NOM", ti, tier, obj, len(rows), rows[20]["obj"] if len(rows) > 20 else None, flush=True)
Path(sys.argv[1]).write_text(json.dumps(out))
print("TW_NOM_DONE", len(out))
