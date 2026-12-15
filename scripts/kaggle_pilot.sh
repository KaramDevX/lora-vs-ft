#!/usr/bin/env bash
# Phase 0 pilot on Kaggle (GPU T4 x2, Internet on). Run from /kaggle/working:
#   git clone -q https://github.com/KaramDevX/lora-vs-ft.git && bash lora-vs-ft/scripts/kaggle_pilot.sh
set -u
cd "$(dirname "$0")/.."
echo "== commit"; git log --oneline -1
echo "== install"; pip install -q -r requirements.txt 2>&1 | tail -n 3
python -c "import torch, transformers, peft, datasets; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'datasets', datasets.__version__)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

echo "== data checks"
python src/pilot_checks.py

echo "== pilot runs (two GPUs)"
CUDA_VISIBLE_DEVICES=0 python src/sweep.py --families pilot --shard 0 --nshards 2 > pilot0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python src/sweep.py --families pilot --shard 1 --nshards 2 > pilot1.log 2>&1 &
wait
grep -hE "^(done|failed|oom)" pilot0.log pilot1.log
if grep -qE "^(failed|oom)" pilot0.log pilot1.log; then echo "== log tails"; tail -n 40 pilot0.log pilot1.log; fi

echo "== profiling smoke run (GPU 0 only, nothing else running)"
CUDA_VISIBLE_DEVICES=0 python src/profile_run.py --methods ft lora_qv --batch_sizes 32 --seq_lens 128 --repeats 1

echo "== collect"
python src/collect.py
echo "== pilot report"; cat tables/pilot_report.md
echo "== length coverage"; cat results/length_coverage.json
echo "== profile records"; for f in profiles/*.json; do echo "--- $f"; python -c "import json,sys; r=json.load(open(sys.argv[1])); r.pop('env',None); print(json.dumps(r, indent=1)[:3000])" "$f"; done

tar czf /kaggle/working/pilot_outputs.tar.gz results profiles tables splits preds pilot0.log pilot1.log
echo "== done"
