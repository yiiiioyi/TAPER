#!/usr/bin/env bash
# DEVELOPMENT - NOT SEALED.  TW single-run launcher.  usage: tw_run.sh <cfg.json>
# pi05 kind: wraps cf_run_v26_f.py through tw_launch_pi05.py (start-up serialised on the shared
# pi05_start.lock, like _cf/Y/y_run_one.sh).  oft kind: tw_oft.py.  ovla kind: tw_ovla.py (original OpenVLA).  smol kind: tw_smol.py (SmolVLA, lerobot env).
set -u
R=/path/to/workspace
V=$R/VISION_DEV/V1E
TW=$V/_cf/TW
CFG=$1
jq_() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));v=d.get(sys.argv[2]);print('' if v is None else v)" "$CFG" "$1"; }
KIND=$(jq_ _tw_kind); TAG=$(jq_ tag); VAR=$(jq_ _tw_variant)
ts() { date '+%F %T'; }
if [ "$KIND" = "pi05" ]; then
  OUTDIR=$(dirname "$(jq_ out)")
else
  OUTDIR=$(jq_ out_dir)
fi
mkdir -p "$OUTDIR"
LOG=$OUTDIR/DRIVER_${TAG}.log
[ -e "$LOG" ] && { echo "TW_REFUSE $LOG exists"; exit 9; }
{ echo "host=$(hostname) start=$(ts) kind=$KIND tag=$TAG variant=$VAR cfg_sha=$(sha256sum "$CFG" | cut -c1-16)"
  for f in canon_twin.py tw_launch_pi05.py tw_oft.py tw_ovla.py tw_smol.py tw_run.sh; do echo "src $f $(sha256sum "$TW/$f" | cut -c1-16)"; done
  nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader; } > "$LOG"
if [ "$KIND" = "pi05" ]; then
  source /path/to/deps/env.sh
  exec 8>>"$V/_cf/Y/locks/pi05_start.lock"
  flock 8
  echo "[$(ts)] TW_START_LOCK acquired" >> "$LOG"
  CF_CONFIG="$CFG" AP5_OUT_DIR="$OUTDIR" GATE009_MIN_FREE_MIB=9216 TW_VARIANT="$VAR" \
    AP5_PHASE_NP=0 AP5_NP_SHRINK_M=0.020 AP5_VISION=v1e \
    "$RCF_PYTHON" -B "$TW/tw_launch_pi05.py" >> "$LOG" 2>&1 &
  pid=$!
  n=0
  until grep -q "PROGRESS ATTEMPT_START" "$LOG" 2>/dev/null; do
    kill -0 "$pid" 2>/dev/null || break
    n=$((n + 1)); [ "$n" -ge 360 ] && break
    sleep 5
  done
  echo "[$(ts)] TW_START_LOCK released" >> "$LOG"
  flock -u 8; exec 8>&-
  wait "$pid"; rc=$?
else
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  RUNNER=tw_oft.py; [ "$KIND" = "ovla" ] && RUNNER=tw_ovla.py
  PY="$R/J2_ENV/bin/python"
  if [ "$KIND" = "smol" ]; then
    RUNNER=tw_smol.py
    PY=/path/to/deps/.conda/envs/lerobotpi0/bin/python
  fi
  "$PY" -B "$TW/$RUNNER" --config "$CFG" >> "$LOG" 2>&1
  rc=$?
fi
if [ "$rc" -ne 0 ] && [ "$rc" -ne 75 ] && tail -60 "$LOG" | grep -qE "OutOfMemoryError|CUDA out of memory|CUDA error|CUBLAS"; then
  echo "[$(ts)] TW_GPU_ERROR_OUTSIDE_EPISODE rc=$rc -> 75" >> "$LOG"; rc=75   # e.g. OOM while loading the model
fi
echo "[$(ts)] TW_DONE rc=$rc" >> "$LOG"
if [ "$rc" -eq 75 ]; then   # RUN_GPU_ABORT (OOM / CUDA error under GPU contention): park the partial run, requeue
  POOL=$TW/runs/pool2.txt
  BAD=$(dirname "$OUTDIR")/_bad; mkdir -p "$BAD"; mv "$OUTDIR" "$BAD/${TAG}_gpuabort_$(date +%m%d%H%M%S)"
  exec 9>>"$POOL.lock"; flock 9
  { echo "$TAG 22000"; cat "$POOL"; } > "$POOL.rq" && mv "$POOL.rq" "$POOL"
  flock -u 9; exec 9>&-
fi
exit $rc
