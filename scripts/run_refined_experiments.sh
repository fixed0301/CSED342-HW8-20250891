#!/usr/bin/env bash
# Problem 3: train and evaluate every refinement experiment.
# Two queues run in parallel, one per GPU. Usage (from the repository root):
#   bash scripts/run_refined_experiments.sh            # GPUs 0 and 1
#   GPU_A=0 GPU_B=0 bash scripts/run_refined_experiments.sh   # single GPU
set -u
GPU_A=${GPU_A:-0}
GPU_B=${GPU_B:-1}
mkdir -p logs

run() {  # run <gpu> <run-name> <preset> <train-config>
  local gpu=$1 name=$2 preset=$3 cfg=$4 out=runs/$2
  if [ -f "$out/summary.json" ]; then echo "skip $name (done)"; return; fi
  rm -rf "$out"
  echo "[$(date +%T)] start $name on cuda:$gpu"
  HW8_PRESET=$preset python train.py --module model_refined --out "$out" \
      --config "$cfg" --device "cuda:$gpu" > "logs/$name.log" 2>&1 || { echo "FAILED $name"; return; }
  python evaluate.py --module model_refined --checkpoint "$out/best.pt" --split val \
      --device "cuda:$gpu" >> "logs/$name.log" 2>&1
  echo "[$(date +%T)] done  $name"
}

BASE=configs/small.json
LR1=configs/refined_lr1e-3.json
LR2=configs/refined_lr2e-3.json

# Queue A: cumulative architecture ablation with the baseline training settings.
(
  run "$GPU_A" r0_baseline        baseline          "$BASE"
  run "$GPU_A" r1_preln           preln             "$BASE"
  run "$GPU_A" r2_preln_rope      preln_rope        "$BASE"
  run "$GPU_A" r3_preln_rope_swiglu preln_rope_swiglu "$BASE"
) &
# Queue B: training-method experiments on the E3 architecture.
(
  run "$GPU_B" r4_swiglu_lr1e-3       preln_rope_swiglu       "$LR1"
  run "$GPU_B" r5_swiglu_lr2e-3       preln_rope_swiglu       "$LR2"
  run "$GPU_B" r6_swiglu_drop0_lr1e-3 preln_rope_swiglu_drop0 "$LR1"
  run "$GPU_B" r7_swiglu_drop0_lr2e-3 preln_rope_swiglu_drop0 "$LR2"
) &
wait
python scripts/collect_results.py
