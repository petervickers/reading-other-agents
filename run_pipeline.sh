#!/usr/bin/env bash
# Full pipeline for the paper. Re-running overwrites results; expect hours on a single GPU.
# Usage: ./run_pipeline.sh            (seeds 0-4)
#        SEEDS="0" ./run_pipeline.sh  (a single seed)
set -euo pipefail

SEEDS=${SEEDS:-"0 1 2 3 4"}
NS=(0 250 1000 5000 20000)       # observer's own training transitions (N sweep)
run() { uv run python "$@"; }

echo "== 1. own-experience datasets"
run scripts/01_generate.py

echo "== 2. forward models (passive, active, joint-mixture heads), then linear-head ablation"
for s in $SEEDS; do
    run scripts/02_train.py --seed "$s" --role passive
    run scripts/02_train.py --seed "$s" --role active
    run scripts/02_train.py --seed "$s" --role activemix
    run scripts/02_train.py --seed "$s" --role activemixu
    run scripts/02_train.py --seed "$s" --role both --linear_head --ckpt_dir outputs/checkpoints/v1_linear_head
done

echo "== 3-4. map read-out and other-agent inference"
run scripts/03_map_readout.py --seeds $SEEDS
run scripts/03_map_readout.py --seeds $SEEDS --ckpt_dir outputs/checkpoints/v1_linear_head --linear_head --tag _abl_linear
run scripts/04_other_agent.py --seeds $SEEDS --tag _N20000

echo "== N sweep"
for n in "${NS[@]}"; do
    for s in $SEEDS; do
        for role in passive active; do
            run scripts/02_train.py --seed "$s" --role "$role" --n_train "$n" --ckpt_dir "outputs/checkpoints/nsweep/N$n"
        done
    done
    run scripts/03_map_readout.py --seeds $SEEDS --ckpt_dir "outputs/checkpoints/nsweep/N$n" --tag "_N$n"
    run scripts/04_other_agent.py --seeds $SEEDS --ckpt_dir "outputs/checkpoints/nsweep/N$n" --tag "_nsweep_N$n"
done

echo "== 5-7. amortised baseline, detection, EM scatter"
run scripts/05_amortised_baseline.py --seeds $SEEDS
run scripts/06_detection.py --seeds $SEEDS
run scripts/07_em_scatter.py --seeds $SEEDS

echo "== 8-9. tables and Figure 1"
run scripts/08_aggregate.py --seeds $SEEDS
run scripts/09_fig_models.py --seeds $SEEDS
