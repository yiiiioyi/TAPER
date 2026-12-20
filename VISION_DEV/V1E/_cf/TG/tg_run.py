#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TG runner: second suite (libero_goal, LIBERO-PRO-style position tiers from mk_goal.py).
"""The lerobot 0.4.4 LIBERO evaluation loop, exactly as _cf/TW/tw_smol.py (reset -> set_init_state -> 10 no-op
settle steps -> LiberoEnv._format_raw_obs -> preprocess_observation -> LiberoProcessorStep -> policy preprocessor ->
select_action -> postprocessor -> env.step; success = env.check_success()), for two lerobot checkpoints trained on
all four LIBERO suites (lerobot/libero): SmolVLA (HuggingFaceVLA/smolvla_libero) and the local pi0.5 finetune.
Step budget 300 (lerobot TASK_SUITE_MAX_STEPS["libero_goal"]).
Arms: BASE, and the frozen FullCanon arms with the true offset (src "truth", e.g. HFT5) through tg_canon.GoalCanon,
with the canonicalisation exactly as _cf/TW/tw_smol.py (shadow observation merged in, executed action through
FullCanon.inject).  Camera identification on libero_goal is not wired yet.
usage: <lerobotpi0 python> tg_run.py --config cfg.json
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
TG = ROOT / "VISION_DEV/V1E/_cf/TG"
HF = ROOT / "MODELS/hf"
CKPTS = {"smol": HF / "models--HuggingFaceVLA--smolvla_libero/snapshots/6721902bc4d61e50a3bfdb11dfb4cb626f05d102",
         "pi05": Path("/path/to/deps/"
                      "outputs_old_backup/pi05_libero_finetune/checkpoints/050000/pretrained_model")}
SRC = ROOT / "J2_SRC/LIBERO/libero/libero"
SUITE = TG / "suite"
MAX_STEPS = {"libero_goal": 300}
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
    tag, kind, suite_name = cfg["tag"], cfg["policy"], cfg["suite"]
    if (out / ("%s_EPISODES.jsonl" % tag)).exists():
        raise SystemExit("TG_REFUSE output exists")
    TW = ROOT / "VISION_DEV/V1E/_cf/TW"
    for d in (str(TW), str(TG)):
        if d not in sys.path:
            sys.path.insert(0, d)
    import numpy as np
    import torch
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.processor.env_processor import LiberoProcessorStep
    from lerobot.processor.pipeline import PolicyProcessorPipeline
    if kind == "smol":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Policy
    elif kind == "pi05":
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as Policy
    else:
        raise SystemExit("TG_REFUSE policy %s" % kind)
    ckpt = CKPTS[kind]
    import canon_twin as CT
    import tg_canon as TC
    for x in cfg["arms"]:
        if x != "BASE" and not (x in CT.FULL and CT.FULL_MODES[x][0] in ("truth", "cd")):
            raise SystemExit("TG_REFUSE arm %s (BASE, true-offset and cd FullCanon arms only)" % x)
    GI, EREF = None, {}
    if any(x != "BASE" and CT.FULL_MODES[x][0] == "cd" for x in cfg["arms"]):
        # camera identification with the goal templates (tg_ident.py); the canonical-scene estimate of the same
        # init comes from the offline table (tg_loc_eval.py, base tier rows), as canon_est_ref on libero_object
        import tg_ident as GI
        GI.setup()
        for f in ("out/TG_LOC_dev.jsonl", "out/TG_LOC_i40.jsonl"):
            if (TG / f).exists():
                for l in open(TG / f):
                    r = json.loads(l)
                    if r["tier"] == "base":
                        EREF[(r["stem"], r["init"])] = r
    IMG_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
    PROP_KEYS = ("robot0_eef_pos", "robot0_eef_quat")

    tf = SUITE / "TG_GOAL_TIERS.json"
    tiers_info = json.loads(tf.read_text()) if tf.exists() else {}
    suite = benchmark.get_benchmark_dict()[suite_name]()
    plans = []
    for tier in cfg["tiers"]:
        for ti in (cfg.get("tasks") or list(range(suite.n_tasks))):
            task = suite.get_task(int(ti))
            stem = Path(task.bddl_file).stem
            info = tiers_info.get(stem, {})
            if tier["name"] == "base":
                bddl = SRC / "bddl_files" / suite_name / (stem + ".bddl")
                initf = SRC / "init_files" / suite_name / (stem + ".pruned_init")
            else:
                if not info.get("obj") or not info["tiers"].get(tier["name"], {}).get("ok"):
                    continue
                folder = "%s_pos_%s" % (suite_name, tier["name"])
                bddl = SUITE / "bddl_files" / folder / (stem + ".bddl")
                initf = SUITE / "init_files" / folder / (stem + ".pruned_init")
            states = torch.load(str(initf), map_location="cpu", weights_only=False)
            bstates = torch.load(str(SRC / "init_files" / suite_name / (stem + ".pruned_init")), map_location="cpu",
                                 weights_only=False)
            valid = None if tier["name"] == "base" else set(info["tiers"][tier["name"]]["valid"])
            for ii in tier["inits"]:
                if valid is not None and ii not in valid:      # bad scene (mk_goal.py validity rule)
                    continue
                plans.append(dict(tier=tier["name"], task=int(ti), stem=stem, init=int(ii), language=task.language,
                                  bddl=str(bddl), obj=TC.GOAL.get(stem, (None, None))[0], dest=TC.GOAL.get(stem, (None, None))[1],
                                  state=np.asarray(states[ii], dtype=np.float64),
                                  base_bddl=str(SRC / "bddl_files" / suite_name / (stem + ".bddl")),
                                  base_state=np.asarray(bstates[ii], dtype=np.float64)))
    print("TG_PLAN policy=%s arms=%s episodes_per_arm=%d" % (kind, cfg["arms"], len(plans)), flush=True)

    def xopen(name):
        return os.fdopen(os.open(str(out / name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w")

    eps = xopen("%s_EPISODES.jsonl" % tag)
    stp = xopen("%s_STEPS.jsonl" % tag)
    eps.write(json.dumps(dict(event="META", tag=tag, policy=kind, ckpt=str(ckpt), config=str(cfg_path),
                              config_sha=sha(cfg_path), runner_sha=sha(Path(__file__).resolve()),
                              start=datetime.datetime.now().isoformat())) + "\n")
    eps.flush()

    torch.manual_seed(7)
    np.random.seed(7)
    t_load = time.time()
    policy = Policy.from_pretrained(str(ckpt))
    policy.config.device = "cuda"
    policy.to("cuda").eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(ckpt),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"},
                                                                 "rename_observations_processor": {"rename_map": {}}})
    env_pre = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
    env_post = PolicyProcessorPipeline(steps=[])
    print("TG_MODEL_READY load_s=%.1f n_action_steps=%s chunk=%s" % (time.time() - t_load, policy.config.n_action_steps,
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
    max_steps = MAX_STEPS[suite_name]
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
            twin = fc = None
            if any(arm != "BASE" for arm in cfg["arms"]) and pl["obj"]:
                twin = CT.Twin(env, pl["bddl"], 256, 256, pl["obj"], OffScreenRenderEnv)
                fc = TC.GoalCanon(twin, OffScreenRenderEnv)
            cur = key
        for arm in cfg["arms"]:
            if arm != "BASE" and not pl["obj"]:      # no movable object of interest: the corrector has nothing to do
                continue
            t_start = time.time()
            err, rows, success, model_ms = None, [], False, []
            canon_ms, lift_t, hf_info, sched = [], None, None, None
            full = arm != "BASE" and fc is not None
            if full and arm in getattr(CT, "SCOPED", ()) and not CT.in_scope(pl["language"]):
                full, hf_info = False, dict(off=True, scoped_out=True)   # HFG7 task scope -> BASE
            try:
                policy.reset()
                env.reset()
                obs = env.set_init_state(pl["state"])
                if twin is not None:
                    twin.begin_episode()
                for _ in range(N_WAIT):
                    obs, reward, done, info = env.step([0, 0, 0, 0, 0, 0, -1])
                t = 0
                while t < max_steps:
                    use = obs
                    if full and sched is None:
                        tb = time.time()
                        src, lmode, hmode = CT.FULL_MODES[arm]
                        fc.gap_min = TC.GAP_MIN.get(arm)
                        est, loc_info = None, None
                        if src == "cd":
                            tl = time.time()
                            o_xy, oi = GI.locate(env, pl["obj"])
                            d_xy, di = (GI.locate(env, pl["dest"]) if pl["dest"] else (None, None))
                            rr = EREF.get((pl["stem"], pl["init"]))
                            loc_info = dict(ms=round(1000.0 * (time.time() - tl), 1), ref_ok=rr is not None,
                                            est_obj=None if o_xy is None else [float(v) for v in o_xy[:2]],
                                            est_dest=None if d_xy is None else [float(v) for v in d_xy[:2]],
                                            n_cand=(oi or {}).get("n_cand"))
                            ok = (o_xy is not None and rr is not None and rr.get("est_obj") is not None
                                  and (pl["dest"] is None or (d_xy is not None and rr.get("est_dest") is not None)))
                            if ok:
                                z = np.zeros(2)
                                est = dict(obj_xy=np.asarray(o_xy)[:2], ref_obj_xy=np.asarray(rr["est_obj"]),
                                           basket_xy=np.asarray(d_xy)[:2] if pl["dest"] else z,
                                           ref_basket_xy=np.asarray(rr["est_dest"]) if pl["dest"] else z)
                        if src == "cd" and est is None:
                            sched = dict(off=True, loc=loc_info)        # no estimate: the episode runs as BASE
                            full = False
                        else:
                            sched = fc.begin(pl["base_bddl"], pl["base_state"], pl["obj"], pl["dest"], lift=lmode,
                                             held=hmode, est=est)
                            sched.update(src=src, lift=lmode, held=hmode, loc=loc_info)
                            fc.qwarm = CT.QWARM.get(arm, False)
                            sched["qwarm"] = fc.qwarm
                            sched["gap_min"] = fc.gap_min
                            if src == "cd":
                                rs_ = env.env
                                t_o = rs_.sim.data.get_body_xpos(rs_.objects_dict[pl["obj"]].root_body)[:2]
                                b_o = np.asarray(fc.nom_q[pl["obj"]])[:2]   # canonical (base) pose, diagnostic only
                                sched["d_err_m"] = float(np.linalg.norm(np.asarray(fc.d)[:2] - (t_o - b_o)))
                                fc.relocate = lambda: GI.locate(env, pl["obj"])[0]
                            else:
                                fc.relocate = lambda: env.env.sim.data.get_body_xpos(
                                    env.env.objects_dict[pl["obj"]].root_body)[:2].copy()
                            if CT.gate_off(arm, fc):                   # HFG5: nothing moved -> BASE
                                sched = CT.gate_info(fc, loc_info)
                                full = False
                        sched["begin_ms"] = round(1000.0 * (time.time() - tb), 1)
                        hf_info = sched
                    if full:
                        tc = time.time()
                        sobs, diag = fc.observe()
                        use = CT.merge(obs, sobs, CT.VARIANTS[arm][1], CT.VARIANTS[arm][2], IMG_KEYS, PROP_KEYS)
                        if lift_t is None and fc.lift_step is not None:
                            lift_t = t
                        hf_info["lift_step"] = diag.get("lift_step")
                        hf_info["true_lift_step"] = diag.get("true_lift_step")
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
                    action = fc.inject(raw.copy()) if full else raw
                    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                    od = (env.env.sim.data.get_body_xpos(env.env.objects_dict[pl["obj"]].root_body)
                          if pl["obj"] else np.zeros(3))
                    rows.append([t, [round(float(v), 5) for v in raw], [round(float(v), 5) for v in action],
                                 [round(float(v), 5) for v in eef], [round(float(v), 5) for v in od],
                                 round(float(abs(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][1])), 5)])
                    obs, reward, done, info = env.step(np.asarray(action, dtype=np.float64))
                    if done or env.check_success():
                        success = True
                        break
                    t += 1
            except Exception as e:
                err = "%s: %s" % (type(e).__name__, e)
                if "OutOfMemory" in type(e).__name__ or "out of memory" in str(e) or "CUDA error" in str(e) or "CUBLAS" in str(e):   # GPU contention: abort, requeue
                    print("RUN_OOM_ABORT", flush=True)
                    os._exit(75)
                traceback.print_exc()
            stp.write(json.dumps(dict(arm=arm, tier=pl["tier"], task=pl["task"], init=pl["init"],
                                      cols=["t", "raw", "action", "eef", "obj", "gap"], rows=rows), separators=(",", ":")) + "\n")
            stp.flush()
            row = dict(event="EPISODE", arm=arm, tier=pl["tier"], task=pl["task"], stem=pl["stem"], init=pl["init"],
                       success=bool(success), steps=len(rows), hf=hf_info, lift_t=lift_t,
                       canon_ms_mean=(sum(canon_ms) / len(canon_ms)) if canon_ms else None,
                       model_ms_mean=(sum(model_ms) / len(model_ms)) if model_ms else None,
                       wall_s=round(time.time() - t_start, 2), error=err,
                       gpu_peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1))
            eps.write(json.dumps(row) + "\n")
            eps.flush()
            n_done += 1
            print("TG_EP n=%d %s %s task%d init%d success=%s steps=%d wall=%.1f err=%s"
                  % (n_done, arm, pl["tier"], pl["task"], pl["init"], success, len(rows), row["wall_s"], err),
                  flush=True)
    eps.write(json.dumps(dict(event="DONE", n=n_done, end=datetime.datetime.now().isoformat())) + "\n")
    eps.close()
    stp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
