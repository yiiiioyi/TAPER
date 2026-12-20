#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TW (W1) OpenVLA-OFT twin-canonicalization runner.
"""The official openvla-oft LIBERO episode loop (run_libero_eval.run_episode, copied line for line:
10 dummy wait steps, queue of 8, prepare_observation -> get_action -> process_action -> env.step),
with ONE change: at a query step the observation handed to prepare_observation may be the shadow
(canonical) observation from canon_twin.Twin.  The executed action is never modified.

arms: BASE (no shadow), C0, C1, C2, C3, EQ (see canon_twin.VARIANTS).
d0 = target-object xy in this tier's init state minus the base tier's, same task and init index
(_cf/TW/out/TW_NOMINAL.json).  Ground-truth d: this is the upper-bound experiment.

usage: J2_ENV/bin/python tw_oft.py --config cfg.json
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path
import tw_pert as TP

ROOT = Path("/path/to/workspace")
V1E = ROOT / "VISION_DEV/V1E"
TW = V1E / "_cf/TW"
OFT = ROOT / "J2_SRC/openvla-oft"
LIB = ROOT / "J2_SRC/LIBERO"
CKPT = ROOT / "MODELS/openvla_oft_libero_object_J2WORK"
PRO = Path("/path/to/deps/"
           "external_benchmarks/LIBERO-PRO-runtime/libero/libero")
RID = {0: "pro-position-020", 1: "pro-position-NH3-cream_cheese", 2: "pro-position-NH3-salad_dressing",
       3: "pro-position-NH3-bbq_sauce", 4: "pro-position-NH3-ketchup", 5: "pro-position-NH3-tomato_sauce",
       6: "pro-position-026", 7: "pro-position-NH3-milk", 8: "pro-position-NH3-chocolate_pudding",
       9: "pro-position-029"}
IMG_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
PROP_KEYS = ("robot0_eef_pos", "robot0_eef_quat")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg_path = Path(a.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["cuda"])
    for k, v in (("MUJOCO_GL", "egl"), ("PYOPENGL_PLATFORM", "egl"),
                 ("LIBERO_CONFIG_PATH", str(ROOT / "J2_SRC/libero_k4_config")),
                 ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("TOKENIZERS_PARALLELISM", "false")):
        os.environ.setdefault(k, v)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tag = cfg["tag"]
    if (out / ("%s_EPISODES.jsonl" % tag)).exists():
        raise SystemExit("TW_REFUSE output exists")
    for p in (str(OFT), str(LIB), str(TW)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(str(OFT))
    import numpy as np
    import torch
    import canon_twin as CT
    from experiments.robot.libero import run_libero_eval as RLE
    from experiments.robot.robot_utils import set_seed_everywhere, get_image_resize_size
    from experiments.robot.libero.libero_utils import get_libero_dummy_action
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    VV, vcfg = None, None
    if any(CT.FULL_MODES.get(a, ("truth",))[0] in ("v1e", "cd") for a in cfg["arms"]):
        CT.owl_compat()
        sys.path.insert(0, str(V1E))
        import v1e_vision_v6_np as VV
        CT.v1e_unit_depth(VV)
        vcfg = json.loads((V1E / "v1e_config.json").read_text())

    nom =json.loads(Path(cfg.get("nominal", str(TW / "out/TW_NOMINAL.json"))).read_text())
    rc = RLE.GenerateConfig()
    rc.pretrained_checkpoint = str(CKPT)
    rc.task_suite_name = "libero_object"
    rc.num_trials_per_task = 1
    rc.center_crop = True
    rc.num_open_loop_steps = 8
    rc.num_images_in_input = 2
    rc.use_proprio = True
    rc.use_l1_regression = True
    rc.use_diffusion = False
    rc.use_film = False
    rc.lora_rank = 32
    rc.env_img_res = 256
    rc.seed = 7
    rc.use_wandb = False
    rc.initial_states_path = "DEFAULT"
    rc.local_log_dir = str(out / "logs")
    rc.run_id_note = tag

    suite = benchmark.get_benchmark_dict()["libero_object"]()
    plans = []
    for tier in cfg["tiers"]:
        for ti in (cfg.get("tasks") or list(range(suite.n_tasks))):
            task = suite.get_task(int(ti))
            stem = Path(task.bddl_file).stem
            folder = "libero_object" if tier["name"] == "base" else "libero_object_temp_" + tier["name"]
            bddl = PRO / "bddl_files" / folder / (stem + ".bddl")
            initf = PRO / "init_files" / folder / (stem + ".pruned_init")
            states = torch.load(str(initf), map_location="cpu")
            bbddl = PRO / "bddl_files" / "libero_object" / (stem + ".bddl")
            bstates = torch.load(str(PRO / "init_files" / "libero_object" / (stem + ".pruned_init")), map_location="cpu")
            nt = nom["%d|%s" % (ti, tier["name"])]
            nb = nom["%d|base" % ti]
            for ii in tier["inits"]:
                o = np.asarray(nt["rows"][ii]["obj"][:2])
                b = np.asarray(nb["rows"][ii]["obj"][:2])
                plans.append(dict(tier=tier["name"], task=int(ti), stem=stem, bddl=str(bddl), init=int(ii),
                                  language=task.language, obj=nt["obj_name"], basket=nt["basket_name"], d0=(o - b).tolist(),
                                  state=np.asarray(states[ii], dtype=np.float64), base_bddl=str(bbddl),
                                  base_state=np.asarray(bstates[ii], dtype=np.float64)))
    print("TW_PLAN arms=%s episodes_per_arm=%d" % (cfg["arms"], len(plans)), flush=True)

    def xopen(name):
        return os.fdopen(os.open(str(out / name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w")

    REPLAY = None                                                   # R6A: recorded canonical-scene actions
    if cfg.get("replay_steps"):
        REPLAY = {}
        for l in open(cfg["replay_steps"]):
            r = json.loads(l)
            REPLAY[(r["task"], r["init"])] = {row[0]: row[3] for row in r["rows"]}
    SLIP = cfg.get("slip_m")                                        # R6B: slip perturbation height (m) or None
    eps = xopen("%s_EPISODES.jsonl" % tag)
    stp = xopen("%s_STEPS.jsonl" % tag)
    meta = dict(event="META", tag=tag, config=str(cfg_path), config_sha=sha(cfg_path),
                runner_sha=sha(Path(__file__).resolve()), canon_sha=sha(TW / "canon_twin.py"),
                lift_m=CT.LIFT_M, ramp_q=CT.RAMP_Q, start=datetime.datetime.now().isoformat())
    eps.write(json.dumps(meta) + "\n")
    eps.flush()

    set_seed_everywhere(rc.seed)
    model, action_head, pp, nap, processor = RLE.initialize_model(rc)
    resize = get_image_resize_size(rc)
    max_steps = RLE.TASK_MAX_STEPS["libero_object"]
    torch.cuda.reset_peak_memory_stats()

    cur, env, twin, fc = None, None, None, None
    n_done = 0
    for pl in plans:
        key = (pl["tier"], pl["task"])
        if key != cur:
            for x in (twin, env):
                if x is not None:
                    try:
                        x.close()
                    except Exception:
                        pass
            env = OffScreenRenderEnv(bddl_file_name=pl["bddl"], camera_heights=256, camera_widths=256)
            env.seed(0)
            twin = None
            if any(arm != "BASE" for arm in cfg["arms"]):
                twin = CT.Twin(env, pl["bddl"], 256, 256, pl["obj"], OffScreenRenderEnv)
                fc = CT.FullCanon(twin, OffScreenRenderEnv)
            cur = key
        for arm in cfg["arms"]:
            t_start = time.time()
            err = None
            rows = []
            success = False
            lift_t = None
            eq_maxdiff = 0.0
            ik_max = 0.0
            canon_ms = []
            n_assist = 0
            kin_used = None
            hf_info = None
            pert_info = None
            try:
                env.reset()
                obs = env.set_init_state(pl["state"])
                pert_info = TP.apply(env, cfg.get("pert"), pl["obj"], pl["basket"])   # experiment A: non-translation perturbation (None: off)
                if twin is not None:
                    twin.begin_episode()
                queue = deque(maxlen=rc.num_open_loop_steps)
                sched = None
                t = 0
                f = None
                g = None
                inj = None
                rec = None if REPLAY is None else REPLAY[(pl["task"], pl["init"])]
                last_g = -1.0
                slip_t, z_ref, q_init = None, None, None
                while t < max_steps + rc.num_steps_wait:
                    if t < rc.num_steps_wait:
                        obs, reward, done, info = env.step(get_libero_dummy_action(rc.model_family))
                        t += 1
                        continue
                    query = len(queue) == 0
                    use = obs
                    if query and arm in CT.FULL and sched is None:
                        tb = time.time()
                        src, lmode, hmode = CT.FULL_MODES[arm]
                        ref = CT.canon_ref(pl["task"], CT.canon_init(arm, pl["init"])) if cfg.get("canon_table", True) else None
                        est, loc_info = None, None
                        if src in ("v1e", "cd"):
                            tl = time.time()
                            loc = VV.Locator(vcfg, mode="v1e", m_threshold=cfg.get("v1e_m", -0.09124958757384516))
                            loc.reset(env, dict(record_id=RID[pl["task"]]), np.zeros(3), np.zeros(2), pl["obj"])
                            rer = CT.canon_est_ref(pl["task"], CT.canon_init(arm, pl["init"]), rule=src)
                            o_xy, cdi = loc.obj_xy, None
                            if src == "cd" and not loc.vision_error:
                                import tw_ident as TI
                                o_xy, cdi = TI.identify(VV, vcfg, *TI.frame(VV._resolve_sim(env), 1.0), pl["obj"])
                            loc_info = dict(cd=cdi, abstain=bool(loc.abstain), error=loc.vision_error,
                                            ms=round(1000.0 * (time.time() - tl), 1), ref_ok=rer is not None,
                                            est_obj=None if loc.obj_xy is None else [float(v) for v in loc.obj_xy[:2]],
                                            est_basket=None if loc.goal_xy is None else [float(v) for v in np.asarray(loc.goal_xy)[:2]])
                            ok = (not loc.abstain) if src == "v1e" else o_xy is not None
                            if ok and not loc.vision_error and rer is not None and loc.goal_xy is not None:
                                est = dict(obj_xy=o_xy, basket_xy=np.asarray(loc.goal_xy),
                                           ref_obj_xy=rer["obj_xy"], ref_basket_xy=rer["basket_xy"])
                        if src != "truth" and est is None:
                            sched = dict(off=True, loc=loc_info)      # no estimate: the episode runs as BASE
                        else:
                            sched = fc.begin(pl["base_bddl"], pl["base_state"], pl["obj"], pl["basket"], ref=ref,
                                             est=est, lift=lmode, held=hmode)
                            sched.update(loc=loc_info, src=src, lift=lmode, held=hmode)
                            fc.qwarm = CT.QWARM.get(arm, False)
                            sched["qwarm"] = fc.qwarm
                            if CT.gate_off(arm, fc):              # HFG5: nothing moved -> BASE
                                sched = CT.gate_info(fc, loc_info)
                            if src == "truth":
                                fc.relocate = lambda: env.env.sim.data.get_body_xpos(
                                    env.env.objects_dict[pl["obj"]].root_body)[:2].copy()
                            else:
                                import tw_ident as TI
                                fc.relocate = lambda: TI.identify(VV, vcfg, *TI.frame(VV._resolve_sim(env), 1.0),
                                                                  pl["obj"])[0]
                            if src != "truth":   # error of the estimated offsets (scoring only)
                                rr = env.env
                                o_c, b_c = np.asarray(ref["obj"]), np.asarray(ref["basket"])
                                o_r = rr.sim.data.get_body_xpos(rr.objects_dict[pl["obj"]].root_body)
                                b_r = rr.sim.data.get_body_xpos(rr.objects_dict[pl["basket"]].root_body)
                                sched["d_err_m"] = float(np.linalg.norm(fc.d[:2] - (o_r[:2] - o_c[:2])))
                                sched["db_err_m"] = float(np.linalg.norm(fc.db[:2] - (b_r[:2] - b_c[:2])))
                        sched["begin_ms"] = round(1000.0 * (time.time() - tb), 1)
                        hf_info = sched
                    if query and arm in CT.FULL and not sched.get("off"):
                        tc = time.time()
                        sobs, diag = fc.observe()
                        use = CT.merge(obs, sobs, CT.VARIANTS[arm][1], CT.VARIANTS[arm][2], IMG_KEYS, PROP_KEYS)
                        ik_max = max(ik_max, diag["ik_ep"])
                        kin_used = diag["kin"]
                        f = 1.0 if not diag["held"] else 0.0
                        g = float(np.linalg.norm(fc.s))
                        if lift_t is None and fc.lift_step is not None:
                            lift_t = t
                        hf_info["true_lift_step"] = diag.get("true_lift_step")
                        hf_info["lift_step"] = diag.get("lift_step")
                        hf_info["gap_at_lift"] = diag.get("gap_at_lift")
                        hf_info["drops"] = fc.drops
                        if fc.held_err:
                            hf_info["held_err_max"] = [round(max(e[0] for e in fc.held_err), 1),
                                                       round(max(e[1] for e in fc.held_err), 1)]
                        if getattr(fc, "aud", None):       # AB7C twin input audit only
                            hf_info["aud"] = fc.aud
                        canon_ms.append(1000.0 * (time.time() - tc))
                    elif query and arm != "BASE" and arm not in CT.FULL:
                        tc = time.time()
                        oz = float(twin.obj_pos()[2])
                        if sched is None:
                            sched = CT.Schedule(arm, pl["d0"], oz)
                            inj = CT.Injector(sched.d0) if arm in CT.INJECT else None
                        f, g = sched.factors(oz)
                        if lift_t is None and sched.lift_q is not None:
                            lift_t = t
                        d_arm = g * sched.d0
                        d_obj = f * sched.d0
                        if inj is not None:
                            d_arm = inj.s.copy() if sched.lift_q is None else f * inj.s
                            if arm in CT.HIDDEN_BACK and sched.lift_q is not None:
                                d_arm = inj.s.copy()
                                d_obj = inj.s.copy()
                        if np.any(d_obj != 0) or np.any(d_arm != 0) or sched.force_zero:
                            sobs, diag = twin.observe(d_obj, CT.KIN.get(arm, "ik"), d_arm=d_arm,
                                                      d_probe=sched.d0)
                            kin_used = diag.get("kin") or kin_used
                            use = CT.merge(obs, sobs, sched.use_img, sched.use_prop, IMG_KEYS, PROP_KEYS)
                            if diag["ik_ep"] is not None:
                                ik_max = max(ik_max, diag["ik_ep"])
                            if arm == "EQ":
                                for k in IMG_KEYS + PROP_KEYS + ("robot0_gripper_qpos",):
                                    eq_maxdiff = max(eq_maxdiff, float(np.max(np.abs(
                                        np.asarray(use[k], dtype=np.float64) - np.asarray(obs[k], dtype=np.float64)))))
                        canon_ms.append(1000.0 * (time.time() - tc))
                    observation, _img = RLE.prepare_observation(use, resize)
                    if query:
                        if rec is not None:                     # R6A: same query cadence, no policy call
                            actions = [None] * rc.num_open_loop_steps
                        else:
                            actions = RLE.get_action(rc, model, observation, pl["language"], processor=processor,
                                                     action_head=action_head, proprio_projector=pp,
                                                     noisy_action_projector=nap, use_film=rc.use_film)
                        queue.extend(actions)
                    action = queue.popleft()
                    if rec is not None:
                        ra = rec.get(t)
                        action = np.asarray(ra if ra is not None else [0, 0, 0, 0, 0, 0, last_g], dtype=np.float64)
                        last_g = float(action[6])
                    else:
                        action = RLE.process_action(action, rc.model_family)
                    if arm in CT.FULL and not sched.get("off"):
                        action = fc.inject(action)
                    elif inj is not None and (sched.lift_q is None or arm in CT.HIDDEN_BACK):
                        dl = inj.step() if sched.lift_q is None else inj.back()
                        action = np.asarray(action, dtype=np.float64).copy()
                        action[:2] = np.clip(action[:2] + dl / CT.UNIT_M, -1.0, 1.0)
                    if (arm in CT.ASSIST and arm not in CT.HIDDEN_BACK and arm not in CT.FULL and sched is not None
                            and sched.lift_q is not None):
                        bxy = env.env.sim.data.get_body_xpos(env.env.objects_dict[pl["basket"]].root_body)[:2]
                        action, _st = CT.carry_assist(action, np.asarray(obs["robot0_eef_pos"])[:2], bxy)
                        n_assist += 1
                    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                    od = env.env.sim.data.get_body_xpos(env.env.objects_dict[pl["obj"]].root_body)
                    rows.append([t, int(query), None if f is None else [round(f, 3), round(g, 3)],
                                 [round(float(v), 5) for v in action],
                                 [round(float(v), 5) for v in eef], [round(float(v), 5) for v in od]])
                    if SLIP:                                    # R6B: the object slips out of the hand
                        ob = env.env.objects_dict[pl["obj"]]
                        if q_init is None:
                            q_init = np.asarray(env.env.sim.data.get_joint_qpos(ob.joints[0]), dtype=np.float64).copy()
                            z_ref = float(od[2])
                        elif slip_t is None and float(od[2]) > z_ref + SLIP:
                            env.env.sim.data.set_joint_qpos(ob.joints[0], q_init)
                            env.env.sim.data.set_joint_qvel(ob.joints[0], np.zeros(6))
                            env.env.sim.forward()
                            slip_t = t
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        success = True
                        break
                    t += 1
            except Exception as e:
                err = "%s: %s" % (type(e).__name__, e)
                traceback.print_exc()
                if "OutOfMemory" in type(e).__name__ or "out of memory" in str(e) or "CUDA error" in str(e) or "CUBLAS" in str(e):   # GPU contention: abort, requeue (tw_run.sh rc 75)
                    print("RUN_GPU_ABORT", flush=True)
                    os._exit(75)
            stp.write(json.dumps(dict(arm=arm, tier=pl["tier"], task=pl["task"], init=pl["init"],
                                      cols=["t", "query", "f", "action", "eef", "obj"], rows=rows),
                                 separators=(",", ":")) + "\n")
            stp.flush()
            row = dict(event="EPISODE", arm=arm, tier=pl["tier"], task=pl["task"], stem=pl["stem"],
                       init=pl["init"], success=bool(success), steps=len(rows), d0=pl["d0"],
                       lift_t=lift_t, n_assist=n_assist, kin=kin_used, hf=hf_info, eq_maxdiff=eq_maxdiff if arm == "EQ" else None, ik_max_m=ik_max,
                       canon_ms_mean=(sum(canon_ms) / len(canon_ms)) if canon_ms else None,
                       wall_s=round(time.time() - t_start, 2), error=err, pert=pert_info,
                       slip_t=slip_t if SLIP else None, replay=REPLAY is not None,
                       gpu_peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1))
            eps.write(json.dumps(row) + "\n")
            eps.flush()
            n_done += 1
            print("TW_EP n=%d %s %s task%d init%d success=%s steps=%d lift=%s ik=%.4f eq=%s err=%s"
                  % (n_done, arm, pl["tier"], pl["task"], pl["init"], success, len(rows), lift_t, ik_max,
                     row["eq_maxdiff"], err), flush=True)
    eps.write(json.dumps(dict(event="DONE", n=n_done, end=datetime.datetime.now().isoformat())) + "\n")
    eps.close()
    stp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
