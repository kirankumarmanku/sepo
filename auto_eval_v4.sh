#!/bin/bash
cd /workspace/sepo
export HF_HOME=/workspace/hf_cache
while true; do
  for STEP in step_0050 step_0075 final; do
    if [ -d "grpo_qwen_kuhn_v4/$STEP" ] && [ ! -f "eval_results/qwen_kuhn_v4_${STEP}_t08/metrics.json" ] && [ ! -f "/tmp/evaling_$STEP" ]; then
      touch "/tmp/evaling_$STEP"
      CUDA_VISIBLE_DEVICES=0 python -m eval.eval_sepo \
          --model Qwen/Qwen3.5-4B \
          --sft-adapter kirankumarmanku/Qwen3.5-4B-sepo-kuhn-sft \
          --adapter "grpo_qwen_kuhn_v4/$STEP" \
          --game kuhn --episodes 16 --temperature 0.8 --max-tokens 512 \
          --lambda-e 1.5 --lambda-c 2.4 --lambda-x 0.0 \
          --label "qwen_kuhn_v4_${STEP}_t08" --output-dir "eval_results/qwen_kuhn_v4_${STEP}_t08" \
          2>&1 | tee "logs/eval_qwen_kuhn_v4_${STEP}_t08.log"
    fi
  done
  [ -f "eval_results/qwen_kuhn_v4_final_t08/metrics.json" ] && break
  sleep 600
done
echo "=== ALL V4 QWEN EVALS DONE ==="
