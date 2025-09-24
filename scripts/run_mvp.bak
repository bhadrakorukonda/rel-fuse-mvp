import argparse
import os
import random
import numpy as np
import torch
def set_seed(seed=1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(1337)
import numpy as np
import torch
from rel_fuse.config import load_cfg
from rel_fuse import data as D, graphs as G
from rel_fuse.models import DenseGNN, Fusion, EntityScorer, to_device
import torch
from rel_fuse.train import train_epoch
from rel_fuse.evaluate import mrr_hits_at_k

def fuse_all(fusion, hs, ht):
    rel_list = []
    for i in range(hs.shape[0]):
        h_s = hs[i].unsqueeze(0)
        h_t = ht[i].unsqueeze(0) if ht is not None else None
        rel_list.append(fusion(h_s, h_t).squeeze(0))
    rel_vecs = torch.stack(rel_list, dim=0)

with torch.no_grad():
    hs = rel_gnn_s(Xs_t, As_t); ht = (rel_gnn_t(Xt_t, At_t) if rel_gnn_t else None)
rel_vecs = fuse_all(fusion, hs, ht)
assert rel_vecs.shape[0] == hs.shape[0], f"rel_vecs rows {rel_vecs.shape[0]} != hs rows {hs.shape[0]}"
rel_list = []
for i in range(hs.shape[0]):
    h_s = hs[i].unsqueeze(0)
    h_t = ht[i].unsqueeze(0) if ht is not None else None
    rel_list.append(fusion(h_s, h_t).squeeze(0))
rel_vecs = torch.stack(rel_list, dim=0)
mrr, hits = mrr_hits_at_k(test, scorer, rel_vecs, k=cfg.eval.k)
print(f"[test] MRR={mrr:.4f}  Hits@{cfg.eval.k}={hits:.4f}")

if __name__ == "__main__":
    import argparse; p=argparse.ArgumentParser()
p.add_argument("--config", type=str, default="configs/default.yaml"); args=p.parse_args()
main()
