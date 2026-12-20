#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TW SmolVLA twin-canonicalization runner (fourth VLA, zero-shot: HFE4 is frozen before
# this model is ever run with it).
"""The lerobot 0.4.4 LIBERO evaluation loop (lerobot/scripts/lerobot_eval.py rollout + lerobot/envs/libero.py
LiberoEnv), single environment:
  reset -> set_init_state -> 10 no-op settle steps (LiberoEnv.num_steps_wait) -> per step:
  LiberoEnv._format_raw_obs -> preprocess_observation -> task -> LiberoProcessorStep (180 deg image flip, state =
  eef pos + axis-angle + gripper qpos) -> policy preprocessor -> policy.select_action -> postprocessor -> env.step;
  280-step budget (TASK_SUITE_MAX_STEPS["libero_object"]), success = env.check_success() as in LiberoEnv.step.
Checkpoint HuggingFaceVLA/smolvla_libero with its own config (n_action_steps = 1: a new chunk every step).

ONE change, identical to tw_oft.py / tw_ovla.py: the observation handed to _format_raw_obs may be the shadow
(canonical) observation from canon_twin.FullCanon, and the executed action passes through FullCanon.inject.
canon_twin.py, tw_ident.py and the reference tables are the frozen files; nothing in them was fitted to this model.
usage: <lerobotpi0 python> tw_smol.py --config cfg.json
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("/path/to/workspace")
V1E = ROOT / "VISION_DEV/V1E"
TW = V1E / "_cf/TW"
HF = ROOT / "MODELS/hf"
CKPT = HF / "models--HuggingFaceVLA--smolvla_libero/snapshots/6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
PRO = Path("/path/to/deps/"
           "external_benchmarks/LIBERO-PRO-runtime/libero/libero")
RID = {0: "pro-position-020", 1: "pro-position-NH3-cream_cheese", 2: "pro-position-NH3-salad_dressing",
       3: "pro-position-NH3-bbq_sauce", 4: "pro-position-NH3-ketchup", 5: "pro-position-NH3-tomato_sauce",
       6: "pro-position-026", 7: "pro-position-NH3-milk", 8: "pro-position-NH3-chocolate_pudding",
       9: "pro-position-029"}
IMG_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
PROP_KEYS = ("robot0_eef_pos", "robot0_eef_quat")
MAX_STEPS = 280
N_WAIT = 10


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
                 ("HF_HUB_CACHE", str(HF)), ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"),
                 ("TOKENIZERS_PARALLELISM", "false")):
        os.environ.setdefault(k, v)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tag = cfg["tag"]
    if (out / ("%s_EPISODES.jsonl" % tag)).exists():
        raise SystemExit("TW_REFUSE output exists")
    if str(TW) not in sys.path:
        sys.path.insert(0, str(TW))
    import numpy as np
    import torch
    import canon_twin as CT
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor.env_processor import LiberoProcessorStep
    from lerobot.processor.pipeline import PolicyProcessorPipeline
    VV, vcfg = None, None
    if any(CT.FULL_MODES.get(x, ("truth",))[0] in ("v1e", "cd") for x in cfg["arms"]):
        CT.owl_compat()
        sys.path.insert(0, str(V1E))
        import v1e_vision_v6_np as VV
        # this runner builds OffScreenRenderEnv directly (as the J2 runners): get_real_depth_map is metric here
        # (checked: rendered vs true camera depth 1.02-1.04 at the object, every extent), so the factor is 1.
        # The per-task V1C factor belongs to the pi0.5 runtime only (deviation 12-05, SmolVLA HFE5 rerun).
        CT.v1e_unit_depth(VV)
        vcfg = json.loads((V1E / "v1e_config.json").read_text())
    for x in cfg["arms"]:
        if x != "BASE" and x not in CT.FULL:
            raise SystemExit("TW_REFUSE arm %s (only BASE and FullCanon arms)" % x)

    nom = json.loads(Path(cfg.get("nominal", str(TW / "out/TW_NOMINAL.json"))).read_text())
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    plans = []
    for tier in cfg["tiers"]:
        for ti in (cfg.get("tasks") or list(range(suite.n_tasks))):
            task = suite.get_task(int(ti))
            stem = Path(task.bddl_file).stem
            folder = "libero_object" if tier["name"] == "base" else "libero_object_temp_" + tier["name"]
            nt = nom.get("%d|%s" % (ti, tier["name"]), {})
            if nt.get("broken") or not nt.get("rows"):
                continue
            states = torch.load(str(PRO / "init_files" / folder / (stem + ".pruned_init")), map_location="cpu",
                                weights_only=False)
            bstates = torch.load(str(PRO / "init_files" / "libero_object" / (stem + ".pruned_init")),
                                 map_location="cpu", weights_only=False)
            for ii in tier["inits"]:
                plans.append(dict(tier=tier["name"], task=int(ti), stem=stem, init=int(ii), language=task.language,
                                  bddl=str(PRO / "bddl_files" / folder / (stem + ".bddl")),
                                  base_bddl=str(PRO / "bddl_files" / "libero_object" / (stem + ".bddl")),
                                  obj=nt["obj_name"], basket=nt["basket_name"],
                                  state=np.asarray(states[ii], dtype=np.float64),
                                  base_state=np.asarray(bstates[ii], dtype=np.float64)))
    print("TW_PLAN arms=%s episodes_per_arm=%d" % (cfg["arms"], len(plans)), flush=True)

    def xopen(name):
        return os.fdopen(os.open(str(out / name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w")

    eps = xopen("%s_EPISODES.jsonl" % tag)
    stp = xopen("%s_STEPS.jsonl" % tag)
    meta = dict(event="META", tag=tag, policy="HuggingFaceVLA/smolvla_libero@6721902", config=str(cfg_path),
                config_sha=sha(cfg_path), runner_sha=sha(Path(__file__).resolve()),
                canon_sha=sha(TW / "canon_twin.py"), ident_sha=sha(TW / "tw_ident.py"),
                start=datetime.datetime.now().isoformat())
    eps.write(json.dumps(meta) + "\n")
    eps.flush()

    torch.manual_seed(7)
    np.random.seed(7)
    t_load = time.time()
    policy = SmolVLAPolicy.from_pretrained(str(CKPT))
    policy.config.device = "cuda"
    policy.to("cuda").eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(CKPT),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"},
                                                                 "rename_observations_processor": {"rename_map": {}}})
    env_pre = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
    env_post = PolicyProcessorPipeline(steps=[])
    print("TW_MODEL_READY load_s=%.1f n_action_steps=%s chunk=%s" % (time.time() - t_load, policy.config.n_action_steps,
                                                                    policy.config.chunk_size), flush=True)
    torch.cuda.reset_peak_memory_stats()

    def fmt(raw, renv):
        """lerobot LiberoEnv._format_raw_obs (obs_type pixels_agent_pos), batch of one."""
        return {"pixels": {"image": raw["agentview_image"][None], "image2": raw["robot0_eye_in_hand_image"][None]},
                "robot_state": {"eef": {"pos": raw["robot0_eef_pos"][None], "quat": raw["robot0_eef_quat"][None],
                                        "mat": renv.robots[0].controller.ee_ori_mat[None]},
                                "gripper": {"qpos": raw["robot0_gripper_qpos"][None],
                                            "qvel": raw["robot0_gripper_qvel"][None]},
                                "joints": {"pos": raw["robot0_joint_pos"][None], "vel": raw["robot0_joint_vel"][None]}}}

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
            err, rows, success = None, [], False
            lift_t, ik_max, canon_ms, model_ms, kin_used, hf_info = None, 0.0, [], [], None, None
            sched = None
            try:
                policy.reset()
                env.reset()
                obs = env.set_init_state(pl["state"])
                if twin is not None:
                    twin.begin_episode()
                for _ in range(N_WAIT):
                    obs, reward, done, info = env.step([0, 0, 0, 0, 0, 0, -1])
                t = 0
                while t < MAX_STEPS:
                    use = obs
                    if arm in CT.FULL and sched is None:
                        tb = time.time()
                        src, lmode, hmode = CT.FULL_MODES[arm]
                        ref = CT.canon_ref(pl["task"], pl["init"])
                        est, loc_info = None, None
                        if src in ("v1e", "cd"):
                            import tw_ident as TI
                            tl = time.time()
                            loc = VV.Locator(vcfg, mode="v1e", m_threshold=cfg.get("v1e_m", -0.09124958757384516))
                            loc.reset(env, dict(record_id=RID[pl["task"]]), np.zeros(3), np.zeros(2), pl["obj"])
                            rer = CT.canon_est_ref(pl["task"], pl["init"], rule=src)
                            o_xy, cdi = loc.obj_xy, None
                            if src == "cd" and not loc.vision_error:
                                o_xy, cdi = TI.identify(VV, vcfg, *TI.frame(VV._resolve_sim(env), loc._fmult(loc._rec)),
                                                        pl["obj"])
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
                                fm = loc._fmult(loc._rec)
                                fc.relocate = lambda: TI.identify(VV, vcfg, *TI.frame(VV._resolve_sim(env), fm),
                                                                  pl["obj"])[0]
                                rr = env.env
                                o_c, b_c = np.asarray(ref["obj"]), np.asarray(ref["basket"])
                                o_r = rr.sim.data.get_body_xpos(rr.objects_dict[pl["obj"]].root_body)
                                b_r = rr.sim.data.get_body_xpos(rr.objects_dict[pl["basket"]].root_body)
                                sched["d_err_m"] = float(np.linalg.norm(fc.d[:2] - (o_r[:2] - o_c[:2])))
                                sched["db_err_m"] = float(np.linalg.norm(fc.db[:2] - (b_r[:2] - b_c[:2])))
                        sched["begin_ms"] = round(1000.0 * (time.time() - tb), 1)
                        hf_info = sched
                    if arm in CT.FULL and not sched.get("off"):
                        tc = time.time()
                        sobs, diag = fc.observe()
                        use = CT.merge(obs, sobs, CT.VARIANTS[arm][1], CT.VARIANTS[arm][2], IMG_KEYS, PROP_KEYS)
                        ik_max = max(ik_max, diag["ik_ep"])
                        kin_used = diag["kin"]
                        if lift_t is None and fc.lift_step is not None:
                            lift_t = t
                        hf_info["true_lift_step"] = diag.get("true_lift_step")
                        hf_info["lift_step"] = diag.get("lift_step")
                        hf_info["gap_at_lift"] = diag.get("gap_at_lift")
                        hf_info["drops"] = fc.drops
                        canon_ms.append(1000.0 * (time.time() - tc))
                    o = preprocess_observation(fmt(use, env.env))
                    o["task"] = [pl["language"]]
                    o = env_pre(o)
                    o = pre(o)
                    tm = time.time()
                    with torch.inference_mode():
                        act = policy.select_action(o)
                    act = post(act)
                    act = env_post({"action": act})["action"]
                    model_ms.append(1000.0 * (time.time() - tm))
                    raw = act.to("cpu").numpy()[0].astype(np.float64)
                    action = raw.copy()
                    if arm in CT.FULL and not sched.get("off"):
                        action = fc.inject(action)
                    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                    od = env.env.sim.data.get_body_xpos(env.env.objects_dict[pl["obj"]].root_body)
                    rows.append([t, [round(float(v), 5) for v in raw], [round(float(v), 5) for v in action],
                                 [round(float(v), 5) for v in eef], [round(float(v), 5) for v in od]])
                    obs, reward, done, info = env.step(np.asarray(action, dtype=np.float64))
                    if done or env.check_success():
                        success = True
                        break
                    t += 1
            except Exception as e:
                err = "%s: %s" % (type(e).__name__, e)
                traceback.print_exc()
                if "OutOfMemory" in type(e).__name__ or "out of memory" in str(e) or "CUDA error" in str(e) or "CUBLAS" in str(e):   # GPU contention: abort, requeue (tw_run.sh rc 75)
                    print("RUN_GPU_ABORT", flush=True)
                    os._exit(75)
            if fc is not None and hf_info is not None and getattr(fc, "held_err", None) and not hf_info.get("off"):
                hf_info["held_err_max"] = [round(max(e[0] for e in fc.held_err), 1),
                                           round(max(e[1] for e in fc.held_err), 1)]
            stp.write(json.dumps(dict(arm=arm, tier=pl["tier"], task=pl["task"], init=pl["init"],
                                      cols=["t", "raw", "action", "eef", "obj"], rows=rows),
                                 separators=(",", ":")) + "\n")
            stp.flush()
            row = dict(event="EPISODE", arm=arm, tier=pl["tier"], task=pl["task"], stem=pl["stem"],
                       init=pl["init"], success=bool(success), steps=len(rows), lift_t=lift_t, kin=kin_used,
                       hf=hf_info, ik_max_m=ik_max,
                       canon_ms_mean=(sum(canon_ms) / len(canon_ms)) if canon_ms else None,
                       model_ms_mean=(sum(model_ms) / len(model_ms)) if model_ms else None,
                       wall_s=round(time.time() - t_start, 2), error=err,
                       gpu_peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1))
            eps.write(json.dumps(row) + "\n")
            eps.flush()
            n_done += 1
            print("TW_EP n=%d %s %s task%d init%d success=%s steps=%d lift=%s wall=%.1f err=%s"
                  % (n_done, arm, pl["tier"], pl["task"], pl["init"], success, len(rows), lift_t,
                     row["wall_s"], err), flush=True)
    eps.write(json.dumps(dict(event="DONE", n=n_done, end=datetime.datetime.now().isoformat())) + "\n")
    eps.close()
    stp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
