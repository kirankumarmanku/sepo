export GEMMA=google/gemma-4-E4B-it
export QWEN=Qwen/Qwen3.5-4B
export SFT_GEMMA_MULTI=kirankumarmanku/gemma-4-E4B-sepo-sft-v2
export SFT_GEMMA_KUHN=kirankumarmanku/gemma-4-E4B-sepo-kuhn-sft
export SFT_GEMMA_NEG=kirankumarmanku/gemma-4-E4B-sepo-neg-gtbench-sft
export SFT_QWEN_MULTI=kirankumarmanku/Qwen3.5-4B-sepo-sft-v2
export SFT_QWEN_KUHN=kirankumarmanku/Qwen3.5-4B-sepo-kuhn-sft

# Game -> SFT adapter, lambdas, lr, beta  (Gemma)
declare -A SFT=( [ipd]=$SFT_GEMMA_MULTI [kuhn]=$SFT_GEMMA_KUHN [negotiation_gt]=$SFT_GEMMA_NEG [auction]=$SFT_GEMMA_MULTI )
declare -A LAM=( [ipd]="2.4 1.0 1.8" [kuhn]="1.5 2.4 0.0" [negotiation_gt]="2.4 2.4 2.4" [auction]="2.4 2.4 2.4" )
declare -A LR=(  [ipd]=1e-5 [kuhn]=3e-6 [negotiation_gt]=1e-5 [auction]=1e-5 )
declare -A BETA=([ipd]=0.1  [kuhn]=0.2  [negotiation_gt]=0.1  [auction]=0.1 )
declare -A SHORT=([ipd]=ipd [kuhn]=kuhn [negotiation_gt]=neg_gt [auction]=auction)

# Qwen SFT adapters (no Qwen negotiation_gt adapter exists yet; see runbook E8)
declare -A SFT_QWEN=( [ipd]=$SFT_QWEN_MULTI [kuhn]=$SFT_QWEN_KUHN [negotiation_gt]=$SFT_QWEN_MULTI [auction]=$SFT_QWEN_MULTI )
