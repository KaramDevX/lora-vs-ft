#!/usr/bin/env bash
# Run one or more run families on Kaggle's 2x T4 and push results to GitHub.
#   bash scripts/kaggle_phase.sh tune
#   bash scripts/kaggle_phase.sh main
#   bash scripts/kaggle_phase.sh a1_rank a2_modules a3_datasize
#   bash scripts/kaggle_phase.sh profile          # full profiling grid on GPU 0 only
# Finished runs already in results/ (from earlier phases, via git) are skipped.
set -u
cd "$(dirname "$0")/.."
PHASE="$*"
DEADLINE=0
if [ "$PHASE" = "deadline" ]; then DEADLINE=1; PHASE="main_fast abl_fast_rank abl_fast_ffn abl_fast_data"; fi
STAMP=$(date -u +%Y%m%dT%H%MZ)
mkdir -p logs

push_results () {   # $1 = commit message
  [ -z "${GITHUB_TOKEN:-}" ] && { echo "(no token: not pushing)"; return; }
  # Only push from Kaggle (or to an explicit test remote): never from a dev machine's debug run.
  [ ! -d /kaggle/working ] && [ -z "${PUSH_URL:-}" ] && { echo "(not on Kaggle: not pushing)"; return; }
  grep -lq '"debug_tiny": true' results/*.json 2>/dev/null && { echo "(debug results present: not pushing)"; return; }
  python src/collect.py > "logs/collect_${STAMP}.txt" 2>&1
  for d in results preds profiles tables splits logs; do [ -e "$d" ] && git add -A "$d"; done
  git -c user.name="Karam Hamad" -c user.email="KaramDevX@users.noreply.github.com" commit -qm "$1" || return 0
  local url="${PUSH_URL:-https://x-access-token:${GITHUB_TOKEN}@github.com/KaramDevX/lora-vs-ft.git}"
  for attempt in 1 2 3; do
    # --autostash: runs still writing files must not block the rebase onto newer remote commits
    git pull -q --rebase --autostash "$url" main 2>&1 | sed "s/${GITHUB_TOKEN}/***/g"
    git push -q "$url" HEAD:main 2>&1 | sed "s/${GITHUB_TOKEN}/***/g"
    if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "pushed: $1"; return; fi   # sed's status would hide a failed push
    echo "push attempt $attempt failed"
    sleep 10
  done
  echo "WARNING: push failed; results are still in this version's output"
}

echo "== commit"; git log --oneline -1
echo "== install"; pip install -q -r requirements.txt 2>&1 | tail -n 3
python -c "import torch, transformers, peft, datasets; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'datasets', datasets.__version__)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

if [ "$PHASE" = "profile" ]; then
  echo "== profiling grid (GPU 0 only)"
  CUDA_VISIBLE_DEVICES=0 python src/profile_run.py 2>&1 | grep -E "^(done|oom)" | tee "logs/profile_${STAMP}.log"
else
  echo "== runs: $PHASE (two GPUs)"
  CUDA_VISIBLE_DEVICES=0 python src/sweep.py --families $PHASE --shard 0 --nshards 2 ${EXTRA_ARGS:-} > "logs/${STAMP}_shard0.log" 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 python src/sweep.py --families $PHASE --shard 1 --nshards 2 ${EXTRA_ARGS:-} > "logs/${STAMP}_shard1.log" 2>&1 &
  P1=$!
  # push partial results every 30 minutes so a timeout never loses finished runs.
  # Short sleeps only: a long-lived sleep would hold the notebook's output pipe open after the runs end.
  ( last=$(date +%s)
    while kill -0 $P0 2>/dev/null || kill -0 $P1 2>/dev/null; do
      sleep 20
      if [ $(( $(date +%s) - last )) -ge 1800 ]; then push_results "Partial results: $PHASE ($STAMP)"; last=$(date +%s); fi
    done ) &
  PUSHER=$!
  wait $P0 $P1
  wait $PUSHER
  echo "== run status counts"; grep -hoE "^(done|failed|oom|skip)" logs/${STAMP}_shard*.log | sort | uniq -c
  grep -hE "^(failed|oom)" logs/${STAMP}_shard*.log && tail -n 40 logs/${STAMP}_shard*.log
  # keep only status lines in the committed logs (full logs stay in the Kaggle output)
  for f in logs/${STAMP}_shard*.log; do [ -d /kaggle/working ] && cp "$f" "/kaggle/working/$(basename "$f")"; grep -E "^(\[|done|failed|oom|skip)" "$f" > "$f.tmp" && mv "$f.tmp" "$f"; done
fi

if [ "$DEADLINE" = "1" ]; then
  push_results "Results: reduced study runs ($STAMP)"
  echo "== reduced profiling (GPU 0) + checkpoint analyses (GPU 1), in parallel"
  CUDA_VISIBLE_DEVICES=0 python src/profile_run.py --batch_sizes 16 32 64 --seq_lens 128 --repeats 1 --steps 150 2>&1 \
    | grep -E "^(done|oom)" > "logs/profile_${STAMP}.log" &
  PP=$!
  CUDA_VISIBLE_DEVICES=1 python src/analysis_gpu.py 2>&1 | grep -vE "Warning|warn|LOAD REPORT|UNEXPECTED|MISSING|^Key|^---|Notes|can be ignored|newly initialized|^$" \
    > "logs/analysis_${STAMP}.log"
  wait $PP
  cat "logs/profile_${STAMP}.log" "logs/analysis_${STAMP}.log"
fi

echo "== collect"
python src/collect.py
push_results "Results: $PHASE ($STAMP, Kaggle 2x T4)"
tar czf "/kaggle/working/outputs_${STAMP}.tar.gz" results preds profiles tables splits logs 2>/dev/null
echo "== done"
