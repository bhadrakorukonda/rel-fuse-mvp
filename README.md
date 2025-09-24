# Rel-Fuse MVP (KG + Text Fusion)

**Claim:** Text features help generalization under inductive shift.

## Quickstart
```bash
python run_mvp.py --data_dir data --out_dir runs/text_on \
  --epochs 50 --dim 256 --dropout 0.2 --use_text 1 --fusion concat

Inductive split (50% held-out relations)
python - << 'PY'
from pathlib import Path; import random
random.seed(42); root=Path("data")
rels=[l.strip().split("\t")[0] for l in (root/'relations.tsv').read_text().splitlines() if l.strip()]
k=max(1, len(rels)//2); hold=set(random.sample(rels, k))
load=lambda p:[tuple(l.strip().split("\t")) for l in (root/p).read_text().splitlines() if l.strip()]
dump=lambda xs,p:(root/p).write_text("\n".join("\t".join(t) for t in xs)+"\n")
tr0,va0,te0=load('train_orig.tsv'),load('valid_orig.tsv'),load('test_orig.tsv')
tr=[t for t in tr0 if t[1] not in hold]; va=[t for t in va0 if t[1] in hold] or va0; te=[t for t in te0 if t[1] in hold] or te0
dump(tr,'train.tsv'); dump(va,'valid.tsv'); dump(te,'test.tsv'); print("Held-out:",sorted(hold))
PY
python run_mvp.py --data_dir data --out_dir runs/inductive50_text_on  \
  --epochs 150 --dim 256 --dropout 0.2 --use_text 1 --fusion concat --early_stop 30

python run_mvp.py --data_dir data --out_dir runs/inductive50_text_off \
  --epochs 150 --dim 256 --dropout 0.2 --use_text 0 --fusion concat --early_stop 30

