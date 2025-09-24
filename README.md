# Rel-Fuse MVP (KG + Text Fusion)

**Claim:** Text features help generalization under inductive shift.

## Quickstart
```bash
python run_mvp.py --data_dir data --out_dir runs/text_on \
  --epochs 50 --dim 256 --dropout 0.2 --use_text 1 --fusion concat
