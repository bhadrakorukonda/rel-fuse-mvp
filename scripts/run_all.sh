#!/usr/bin/env bash
set -euo pipefail

# 1) make 50% inductive split
python - << 'PY'
from pathlib import Path; import random
random.seed(42); root=Path("data")
rels=[l.strip().split("\t")[0] for l in (root/"relations.tsv").read_text().splitlines() if l.strip()]
k=max(1, len(rels)//2); hold=set(random.sample(rels, k))
def load(p): return [tuple(l.strip().split("\t")) for l in (root/p).read_text().splitlines() if l.strip()]
def dump(tris,p): (root/p).write_text("\n".join("\t".join(t) for t in tris) + "\n")
train=[t for t in load("train_orig.tsv") if t[1] not in hold]
valid=[t for t in load("valid_orig.tsv") if t[1] in hold] or load("valid_orig.tsv")
test =[t for t in load("test_orig.tsv")  if t[1] in hold] or load("test_orig.tsv")
dump(train,"train.tsv"); dump(valid,"valid.tsv"); dump(test,"test.tsv")
print("Held-out relations (50%):", sorted(list(hold)))
PY

# 2) runs
python run_mvp.py --data_dir data --out_dir runs/inductive50_text_on  \
  --epochs 150 --dim 256 --dropout 0.2 --use_text 1 --fusion concat --early_stop 30

python run_mvp.py --data_dir data --out_dir runs/inductive50_text_off \
  --epochs 150 --dim 256 --dropout 0.2 --use_text 0 --fusion concat --early_stop 30

# 3) plot
python - << 'PY'
import pandas as pd, matplotlib.pyplot as plt, os
on  = pd.read_csv('runs/inductive50_text_on/log.csv')
off = pd.read_csv('runs/inductive50_text_off/log.csv')
on, off = on[on.split=='test'], off[off.split=='test']
plt.figure(); plt.plot(on.epoch,on.MRR,label='ON'); plt.plot(off.epoch,off.MRR,label='OFF')
plt.xlabel('epoch'); plt.ylabel('MRR'); plt.title('Inductive(50%): Text ON vs OFF')
plt.legend(); os.makedirs('figures', exist_ok=True); plt.tight_layout()
plt.savefig('figures/inductive50_ablation_mrr.png', dpi=200)
print('Saved -> figures/inductive50_ablation_mrr.png')
PY
