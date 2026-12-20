#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TG: LIBERO-PRO-style object-position perturbation for libero_goal (second suite).
# Rule (as in LIBERO-PRO libero_object_temp_*): the region of the manipulated object is translated by k * 0.07 m along
# one table axis; nothing else in the file changes.  libero_goal shares one kitchen scene, so the destination (plate,
# bowl, stove, cabinet top, rack) stays where it was.  Both signs are used because the base layout is cramped.
# Per init (after 20 settle steps): the shifted object within 3 cm of its shifted region centre, every other movable
# object within 3.5 cm of where it rests in the base scene, and every movable object at its base resting height
# (+-5 mm: nothing stacked on another object or a fixture edge).  Inits that fail are listed as bad scenes (as
# TW_BAD_SCENES for libero_object); a (task, tier) is kept if >= 40 of 50 inits pass and the placement sampler never
# gives up.  All 50 states are saved (LIBERO .pruned_init) with the valid list in TG_GOAL_TIERS.json.
# usage: J2_ENV python mk_goal.py <cuda>
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path("/path/to/workspace")
os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES=sys.argv[1],
                  LIBERO_CONFIG_PATH=str(ROOT / "J2_SRC/libero_k4_config"))
sys.path.insert(0, str(ROOT / "J2_SRC/LIBERO"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

SRC = ROOT / "J2_SRC/LIBERO/libero/libero"
OUT = ROOT / "VISION_DEV/V1E/_cf/TG/suite"
STEP = 0.07
TIERS = {"x0.1": (STEP, 0), "x0.2": (2 * STEP, 0), "xn0.1": (-STEP, 0), "xn0.2": (-2 * STEP, 0),
         "y0.1": (0, STEP), "y0.2": (0, 2 * STEP), "yn0.1": (0, -STEP), "yn0.2": (0, -2 * STEP)}
MOVABLE = {"akita_black_bowl_1": "akita_black_bowl_region", "plate_1": "plate_region",
           "wine_bottle_1": "wine_bottle_region", "cream_cheese_1": "cream_cheese_region"}
# destination object per task (None: a fixture region, which never moves)
DEST = {"open_the_top_drawer_and_put_the_bowl_inside": None, "push_the_plate_to_the_front_of_the_stove": None,
        "put_the_bowl_on_the_plate": "plate_1", "put_the_bowl_on_the_stove": None,
        "put_the_bowl_on_top_of_the_cabinet": None, "put_the_cream_cheese_in_the_bowl": "akita_black_bowl_1",
        "put_the_wine_bottle_on_the_rack": None, "put_the_wine_bottle_on_top_of_the_cabinet": None}
N_INIT = 50
MIN_VALID = 40


def shift_region(txt, region, dx, dy):
    pat = re.compile(r"(\(%s\s*\(:target main_table\)\s*\(:ranges \(\s*\()([^)]*)(\))" % re.escape(region))
    m = pat.search(txt)
    assert m, region
    x0, y0, x1, y1 = (float(v) for v in m.group(2).split())
    new = "%r %r %r %r" % (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
    return txt[:m.start(2)] + new + txt[m.end(2):], ((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy)


def obj_of_interest(txt):
    m = re.search(r"\(:obj_of_interest\s+([^)]*)\)", txt)
    return m.group(1).split()


def main():
    report = {}
    for f in sorted((SRC / "bddl_files/libero_goal").glob("*.bddl")):
        stem = f.stem
        txt = f.read_text()
        ooi = [o for o in obj_of_interest(txt) if o in MOVABLE]
        if not ooi:
            report[stem] = dict(obj=None, note="no movable object of interest: base tier only")
            continue
        obj = ooi[0]
        report[stem] = dict(obj=obj, dest=DEST[stem], tiers={})
        benv = OffScreenRenderEnv(bddl_file_name=str(f), camera_heights=64, camera_widths=64)
        benv.seed(0)
        bst = torch.load(str(SRC / "init_files/libero_goal" / (stem + ".pruned_init")), weights_only=False)
        benv.reset()
        benv.set_init_state(np.asarray(bst[0], dtype=np.float64))
        for _ in range(20):
            benv.step([0, 0, 0, 0, 0, 0, -1])
        bpos = {n: benv.env.sim.data.get_body_xpos(benv.env.objects_dict[n].root_body).copy()
                for n in MOVABLE if n in benv.env.objects_dict}
        benv.close()
        for tier, (dx, dy) in TIERS.items():
            new, ctr = shift_region(txt, MOVABLE[obj], dx, dy)
            d = OUT / "bddl_files" / ("libero_goal_pos_" + tier)
            d.mkdir(parents=True, exist_ok=True)
            bp = d / f.name
            bp.write_text(new)
            states, valid, bad, why = [], [], {}, None
            try:
                env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=64, camera_widths=64)
                env.seed(0)
                for i in range(N_INIT):
                    env.reset()
                    s = env.get_sim_state().copy()
                    for _ in range(20):
                        env.step([0, 0, 0, 0, 0, 0, -1])
                    rs = env.env
                    msg = []
                    for n, b in bpos.items():
                        p = rs.sim.data.get_body_xpos(rs.objects_dict[n].root_body)
                        if abs(p[2] - b[2]) > 0.005:
                            msg.append("%s z %+.3f" % (n, p[2] - b[2]))
                        if n == obj:
                            off = float(np.hypot(p[0] - ctr[0], p[1] - ctr[1]))
                            if off > 0.03:
                                msg.append("%s %.3f m from the shifted centre" % (n, off))
                        elif float(np.hypot(p[0] - b[0], p[1] - b[1])) > 0.035:
                            msg.append("%s moved %.3f m" % (n, float(np.hypot(p[0] - b[0], p[1] - b[1]))))
                    states.append(s)
                    if msg:
                        bad[i] = "; ".join(msg)
                    else:
                        valid.append(i)
                env.close()
            except Exception as e:                           # placement sampler gave up, etc.
                why = "%s: %s" % (type(e).__name__, str(e)[:200])
            ok = why is None and len(valid) >= MIN_VALID
            if why is None and not ok:
                why = "%d of %d inits valid; e.g. %s" % (len(valid), N_INIT, next(iter(bad.values()), ""))
            report[stem]["tiers"][tier] = dict(ok=ok, why=why, centre=[round(c, 4) for c in ctr], valid=valid,
                                               bad=bad)
            if ok:
                di = OUT / "init_files" / ("libero_goal_pos_" + tier)
                di.mkdir(parents=True, exist_ok=True)
                torch.save(np.stack(states), str(di / (stem + ".pruned_init")))
            else:
                bp.unlink()
            print(stem, tier, ("OK %d valid" % len(valid)) if ok else "INFEASIBLE " + str(why), flush=True)
    (OUT / "TG_GOAL_TIERS.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
