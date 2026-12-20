#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TW original-OpenVLA twin-canonicalization runner (third VLA).
"""The official OpenVLA LIBERO episode loop (openvla/experiments/robot/libero/run_libero_eval.py:
10 dummy wait steps, 280-step budget for libero_object, get_libero_image(224) -> centre crop 0.9 ->
predict_action(do_sample=False, unnorm_key="libero_object") -> normalize_gripper_action(binarize) ->
invert_gripper_action -> env.step), with the image/gripper helpers taken verbatim from the W5 runner
_cf/W/w1_ovla_run_v11.py (which copies them line for line from the official repository).

ONE change, identical to tw_oft.py: at every step (OpenVLA queries every step, single camera, no proprio)
the observation handed to get_libero_image may be the shadow (canonical) observation from
canon_twin.FullCanon, and the executed action passes through FullCanon.inject (hidden steering).
canon_twin.py, tw_ident.py and the reference tables are the frozen HFE3 files; nothing in them was
fitted to this model.

arms: BASE, and every canon_twin.FULL arm (HFU, HFE3, ...).
One env per (tier, task), reused across init states, as in the official loop and tw_oft.py.
usage: J2_ENV/bin/python tw_ovla.py --config cfg.json
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("/path/to/workspace")
V1E = ROOT / "VISION_DEV/V1E"
TW = V1E / "_cf/TW"
W = V1E / "_cf/W"
CKPT = W / "models/openvla-7b-finetuned-libero-object"
LIB = ROOT / "J2_SRC/LIBERO"
PRO = Path("/path/to/deps/"
           "external_benchmarks/LIBERO-PRO-runtime/libero/libero")
OVLA_REF = W / "w1_ovla_run_v11.py"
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
                 ("HF_ENDPOINT", "https://hf-mirror.com"),
                 ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("TOKENIZERS_PARALLELISM", "false")):
        os.environ.setdefault(k, v)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tag = cfg["tag"]
    if (out / ("%s_EPISODES.jsonl" % tag)).exists():
        raise SystemExit("TW_REFUSE output exists")
    for p in (str(LIB), str(TW)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import torch
    import canon_twin as CT
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    spec = importlib.util.spec_from_file_location("w1_ovla_ref", str(OVLA_REF))
    OV = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(OV)        # defines functions only (official helpers); no side effects
    VV, vcfg = None, None
    if any(CT.FULL_MODES.get(x, ("truth",))[0] in ("v1e", "cd") for x in cfg["arms"]):
        CT.owl_compat()
        sys.path.insert(0, str(V1E))
        import v1e_vision_v6_np as VV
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
            states = torch.load(str(PRO / "init_files" / folder / (stem + ".pruned_init")), map_location="cpu")
            bstates = torch.load(str(PRO / "init_files" / "libero_object" / (stem + ".pruned_init")), map_location="cpu")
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
    meta = dict(event="META", tag=tag, policy="openvla-7b-finetuned-libero-object", config=str(cfg_path),
                config_sha=sha(cfg_path), runner_sha=sha(Path(__file__).resolve()),
                canon_sha=sha(TW / "canon_twin.py"), ident_sha=sha(TW / "tw_ident.py"),
                ovla_ref_sha=sha(OVLA_REF), start=datetime.datetime.now().isoformat())
    eps.write(json.dumps(meta) + "\n")
    eps.flush()

    from transformers import AutoModelForVision2Seq, AutoProcessor
    torch.manual_seed(7)
    np.random.seed(7)
    t_load = time.time()
    model = AutoModelForVision2Seq.from_pretrained(str(CKPT), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                   trust_remote_code=True, attn_implementation="eager").to("cuda:0").eval()
    proc = AutoProcessor.from_pretrained(str(CKPT), trust_remote_code=True)
    print("TW_MODEL_READY load_s=%.1f" % (time.time() - t_load), flush=True)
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
            err, rows, success = None, [], False
            lift_t, ik_max, canon_ms, model_ms, kin_used, hf_info = None, 0.0, [], [], None, None
            sched = None
            try:
                env.reset()
                obs = env.set_init_state(pl["state"])
                if twin is not None:
                    twin.begin_episode()
                t = 0
                while t < MAX_STEPS + N_WAIT:
                    if t < N_WAIT:
                        obs, reward, done, info = env.step(OV.get_libero_dummy_action())
                        t += 1
                        continue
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
                    img = OV.get_libero_image(use, 224)
                    inputs = OV.preprocess(proc, img, OV.build_prompt(pl["language"]), True, "cuda:0", torch.bfloat16)
                    tm = time.time()
                    with torch.no_grad():
                        bi = {k: v for k, v in inputs.items() if k != "attention_mask"}
                        act = model.predict_action(**bi, unnorm_key="libero_object", do_sample=False)
                    model_ms.append(1000.0 * (time.time() - tm))
                    action = OV.normalize_gripper_action(np.asarray(act, dtype=np.float64).copy(), binarize=True)
                    action = OV.invert_gripper_action(action)
                    if arm in CT.FULL and not sched.get("off"):
                        action = fc.inject(action)
                    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                    od = env.env.sim.data.get_body_xpos(env.env.objects_dict[pl["obj"]].root_body)
                    rows.append([t, [round(float(v), 5) for v in act], [round(float(v), 5) for v in action],
                                 [round(float(v), 5) for v in eef], [round(float(v), 5) for v in od]])
                    obs, reward, done, info = env.step(np.asarray(action, dtype=np.float64).tolist())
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
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    eps.write(json.dumps(dict(event="DONE", n=n_done, end=datetime.datetime.now().isoformat())) + "\n")
    eps.close()
    stp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
