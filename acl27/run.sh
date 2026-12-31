source acl27/env.sh

train_gemma () {  # usage: train_gemma <game> <arm> <seed> <lam_e> <lam_c> <lam_x> [sft_adapter]
  local G=$1 ARM=$2 SEED=$3 LE=$4 LC=$5 LX=$6 SFTA=${7:-${SFT[$1]}}
  local OUT=grpo_gemma4_${SHORT[$G]}_acl27_${ARM}_s${SEED}
  test ! -e "$OUT" || { echo "EXISTS $OUT"; return 1; }
  mkdir -p logs
  python -m train.grpo --model "$SFTA" --base-model $GEMMA --game $G \
    --lora --lora-rank 16 --ref-4bit --iters 100 --n-rollouts 4 \
    --temperature 0.8 --max-new-tokens 512 --lr ${LR[$G]} --beta ${BETA[$G]} \
    --lambda-e $LE --lambda-c $LC --lambda-x $LX --token-type-ids \
    --save-every 25 --log-every 5 --seed $SEED --output-dir "$OUT" \
    2>&1 | tee "logs/$OUT.log"
}

eval_gemma () {  # usage: eval_gemma <game> <run_dir_or_-> <ckpt|base|sft> <label> [extra eval args...]
  local G=$1 RUN=$2 CK=$3 LABEL=$4; shift 4
  read LE LC LX <<< "${LAM[$G]}"     # ALWAYS the game's SEPO lambdas (guardrail 4)
  local OUT=eval_results/$LABEL
  test ! -e "$OUT" || { echo "EXISTS $OUT"; return 1; }
  mkdir -p logs eval_results
  local ADP=()
  case $CK in
    base) ADP=() ;;
    sft)  ADP=(--adapter "${SFT[$G]}") ;;
    *)    ADP=(--sft-adapter "${SFT_OVERRIDE:-${SFT[$G]}}" --adapter "$RUN/$CK") ;;
  esac
  python -m eval.eval_sepo --model $GEMMA "${ADP[@]}" --game $G \
    --episodes 16 --temperature 0.8 --max-tokens 512 --token-type-ids \
    --lambda-e $LE --lambda-c $LC --lambda-x $LX \
    --label "$LABEL" --output-dir "$OUT" "$@" 2>&1 | tee "logs/$LABEL.log"
}

eval_all_ckpts () {  # usage: eval_all_ckpts <game> <run_dir> [extra eval args...]
  local G=$1 RUN=$2; shift 2
  for CK in step_0025 step_0050 step_0075 final; do
    [ -d "$RUN/$CK" ] && eval_gemma $G "$RUN" $CK "${RUN#grpo_}_${CK}_t08" "$@"
  done
}

# Qwen variants: identical except base model / SFT adapters and NO
# --token-type-ids (runbook A4).
train_qwen () {  # usage: train_qwen <game> <arm> <seed> <lam_e> <lam_c> <lam_x> [sft_adapter]
  local G=$1 ARM=$2 SEED=$3 LE=$4 LC=$5 LX=$6 SFTA=${7:-${SFT_QWEN[$1]:-}}
  if [ -z "$SFTA" ]; then echo "NO QWEN SFT ADAPTER FOR $G (pass one explicitly)"; return 1; fi
  local OUT=grpo_qwen_${SHORT[$G]}_acl27_${ARM}_s${SEED}
  test ! -e "$OUT" || { echo "EXISTS $OUT"; return 1; }
  mkdir -p logs
  python -m train.grpo --model "$SFTA" --base-model $QWEN --game $G \
    --lora --lora-rank 16 --ref-4bit --iters 100 --n-rollouts 4 \
    --temperature 0.8 --max-new-tokens 512 --lr ${LR[$G]} --beta ${BETA[$G]} \
    --lambda-e $LE --lambda-c $LC --lambda-x $LX \
    --save-every 25 --log-every 5 --seed $SEED --output-dir "$OUT" \
    2>&1 | tee "logs/$OUT.log"
}

eval_qwen () {  # usage: eval_qwen <game> <run_dir_or_-> <ckpt|base|sft> <label> [extra eval args...]
  local G=$1 RUN=$2 CK=$3 LABEL=$4; shift 4
  read LE LC LX <<< "${LAM[$G]}"     # ALWAYS the game's SEPO lambdas (guardrail 4)
  local OUT=eval_results/$LABEL
  test ! -e "$OUT" || { echo "EXISTS $OUT"; return 1; }
  mkdir -p logs eval_results
  local ADP=()
  case $CK in
    base) ADP=() ;;
    sft)
      if [ -z "${SFT_QWEN[$G]:-}" ]; then echo "NO QWEN SFT ADAPTER FOR $G"; return 1; fi
      ADP=(--adapter "${SFT_QWEN[$G]}") ;;
    *)
      if [ -z "${SFT_OVERRIDE:-${SFT_QWEN[$G]:-}}" ]; then echo "NO QWEN SFT ADAPTER FOR $G (set SFT_OVERRIDE)"; return 1; fi
      ADP=(--sft-adapter "${SFT_OVERRIDE:-${SFT_QWEN[$G]}}" --adapter "$RUN/$CK") ;;
  esac
  python -m eval.eval_sepo --model $QWEN "${ADP[@]}" --game $G \
    --episodes 16 --temperature 0.8 --max-tokens 512 \
    --lambda-e $LE --lambda-c $LC --lambda-x $LX \
    --label "$LABEL" --output-dir "$OUT" "$@" 2>&1 | tee "logs/$LABEL.log"
}

eval_all_ckpts_qwen () {  # usage: eval_all_ckpts_qwen <game> <run_dir> [extra eval args...]
  local G=$1 RUN=$2; shift 2
  for CK in step_0025 step_0050 step_0075 final; do
    [ -d "$RUN/$CK" ] && eval_qwen $G "$RUN" $CK "${RUN#grpo_}_${CK}_t08" "$@"
  done
}
