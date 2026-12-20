#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  Precomputes the canonical (base-tier) scene for every libero_object task and init index,
# exactly as FullCanon.begin builds it at run time (reset, set_init_state, 10 dummy steps), so that begin() at run
# time is a table lookup instead of building and stepping a base environment.
# Output: out/TW_CANON_TABLE.npz  keys "<task>|<init>|<field>" (nom_q:<object>, q_c0, p_c0, obj, basket).
# usage: J2_ENV/bin/python tw_canon_table.py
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

nom = json.loads((TW / "out/TW_NOMINAL.json").read_text())
suite = benchmark.get_benchmark_dict()["libero_object"]()
out = {}
for ti in range(suite.n_tasks):
    stem = Path(suite.get_task(ti).bddl_file).stem
    nb = nom["%d|base" % ti]
    obj, basket = nb["obj_name"], nb["basket_name"]
    st = torch.load(str(PRO / "init_files/libero_object" / (stem + ".pruned_init")), map_location="cpu")
    env = OffScreenRenderEnv(bddl_file_name=str(PRO / "bddl_files/libero_object" / (stem + ".bddl")),
                             camera_heights=64, camera_widths=64)
    env.seed(0)
    for ii in range(len(st)):
        env.reset()
        env.set_init_state(np.asarray(st[ii], dtype=np.float64))
        for _ in range(10):
            env.step([0, 0, 0, 0, 0, 0, -1])
        rs = env.env
        k = "%d|%d|" % (ti, ii)
        for n, ob in rs.objects_dict.items():
            if ob.joints:
                a = int(rs.sim.model.get_joint_qpos_addr(ob.joints[-1])[0])
                out[k + "nom_q:" + n] = rs.sim.data.qpos[a:a + 7].copy()
        rob = rs.robots[0]
        out[k + "q_c0"] = rs.sim.data.qpos[np.asarray(rob._ref_joint_pos_indexes, dtype=int)].copy()
        out[k + "p_c0"] = rs.sim.data.site_xpos[int(rob.eef_site_id)].copy()
        out[k + "obj"] = rs.sim.data.get_body_xpos(rs.objects_dict[obj].root_body).copy()
        out[k + "basket"] = rs.sim.data.get_body_xpos(rs.objects_dict[basket].root_body).copy()
    env.close()
    print("task", ti, "inits", len(st), flush=True)
np.savez(str(TW / "out/TW_CANON_TABLE.npz"), **out)
print("keys", len(out))
