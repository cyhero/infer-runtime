#!/bin/bash
# Phase 9 real-model serving report driver.
# Fresh server per cell (quant x prefix mode x concurrency x round), because inferctl
# restarts the bodies round-robin at the first body on every invocation; reusing a
# server would turn repeated prompts into full prefix-cache hits.
set -u
cd /workspace/infer-runtime
OUT=bench/results/phase9
INF=${INF:-./tools/inferctl/inferctl}
DUR=${DUR:-10s}
ROUNDS=${ROUNDS:-3}
PORT=18110
rss_kb() { awk '/VmRSS/ {print $2}' /proc/$1/status; }
hwm_kb() { awk '/VmHWM/ {print $2}' /proc/$1/status; }
echo "quant,prefix,concurrency,round,rss_kb_loaded,rss_kb_after,hwm_kb_after" > $OUT/rss.csv
for quant in f32 q8_0; do
 for prefix in unique shared_prefix; do
  for round in $(seq 1 $ROUNDS); do
   for c in 1 4 8; do
    ./build-release/infer_server --port $PORT --model-dir models/SmolLM2-135M --quant $quant --threads 8 --kv-blocks 512 > $OUT/server_${quant}_${prefix}.log 2>&1 &
    SP=$!
    for i in $(seq 1 200); do curl -s -o /dev/null http://127.0.0.1:$PORT/healthz && break; sleep 0.2; done
    L=$(rss_kb $SP)
    f=$OUT/bench_${quant}_${prefix}_c${c}_r${round}.json
    $INF bench -stream -url http://127.0.0.1:$PORT/v1/completions -bodies-file $OUT/bodies_${prefix}.jsonl -c $c -d $DUR -json > $f 2> $OUT/bench_${quant}_${prefix}_c${c}_r${round}.err
    echo "$quant,$prefix,$c,$round,$L,$(rss_kb $SP),$(hwm_kb $SP)" >> $OUT/rss.csv
    kill -INT $SP; sleep 1; kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null
   done
  done
 done
done
echo done
