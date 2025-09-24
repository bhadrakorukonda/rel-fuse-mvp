#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rel-fuse-mvp — clean, robust baseline
- Pure PyTorch; auto device (CUDA/ROCm/CPU)
- Relation co-occurrence graph -> tiny relation-GNN (structural vectors)
- Hashed char-n-gram text embedder for relation names/descriptions (textual vectors)
- FusionHead (robust to text ON/OFF; concat or sum)
- DistMult-style triple scorer
- MRR / Hits@K eval, CSV logs, AMP, early stopping, checkpoints

Expected data (TSV, tab-separated, no header):
  data/entities.tsv          -> one per line: <entity_id>
  data/relations.tsv         -> <relation_id>\t<name_optional>\t<desc_optional>
  data/train.tsv             -> <head>\t<relation>\t<tail>
  data/valid.tsv             -> <head>\t<relation>\t<tail>
  data/test.tsv              -> <head>\t<relation>\t<tail>

Example quick run:
  python run_mvp.py --data_dir data --out_dir runs/quick --epochs 10 --dim 128 --use_text 1 --fusion concat
"""
from __future__ import annotations
import argparse, os, time, csv, random
from typing import List, Tuple, Dict
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from contextlib import nullcontext


# -----------------------
# Utils
# -----------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def device_auto() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# -----------------------
# Data loading
# -----------------------
def read_entities(path: str) -> List[str]:
    ents = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                ents.append(s)
    return ents

def read_relations(path: str) -> List[Tuple[str, str, str]]:
    rels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            rid = parts[0]
            name = parts[1] if len(parts) > 1 else ""
            desc = parts[2] if len(parts) > 2 else ""
            rels.append((rid, name, desc))
    return rels

def read_triples(path: str) -> List[Tuple[str, str, str]]:
    triples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            h, r, t = line.rstrip("\n").split("\t")
            triples.append((h, r, t))
    return triples


# -----------------------
# Indexers
# -----------------------
class Vocab:
    def __init__(self, items: List[str]):
        self.stoi: Dict[str, int] = {s: i for i, s in enumerate(items)}
        self.itos: List[str] = items
    def __len__(self): return len(self.itos)
    def get(self, s: str) -> int: return self.stoi[s]
    def has(self, s: str) -> bool: return s in self.stoi


# -----------------------
# Co-occurrence relation graph (relations = nodes)
# Connect r1--r2 if there exists an entity x with paths (?, r1) -> x -> (r2, ?)
# Add self-loops and degree normalization (D^-1/2 A D^-1/2).
# -----------------------
def build_relation_graph(num_rel: int, train_idx: List[Tuple[int,int,int]]):
    out_by_head = defaultdict(list)  # e -> [(r, t)]
    in_by_tail  = defaultdict(list)  # e -> [(r, h)]
    for h, r, t in train_idx:
        out_by_head[h].append((r, t))
        in_by_tail[t].append((r, h))

    edges = set()
    mids = set(out_by_head.keys()) | set(in_by_tail.keys())
    for x in mids:
        outs = out_by_head.get(x, [])
        ins  = in_by_tail.get(x, [])
        for r_in, _h in ins:
            for r_out, _t in outs:
                edges.add((r_in, r_out))
                edges.add((r_out, r_in))

    if not edges:
        rows = np.arange(num_rel, dtype=np.int64)
        cols = np.arange(num_rel, dtype=np.int64)
        vals = np.ones(num_rel, dtype=np.float32)
        return np.stack([rows, cols], 0), vals

    rows, cols = zip(*sorted(edges))
    rows = np.array(rows, dtype=np.int64)
    cols = np.array(cols, dtype=np.int64)
    vals = np.ones_like(rows, dtype=np.float32)

    # self-loops
    self_rows = np.arange(num_rel, dtype=np.int64)
    self_cols = np.arange(num_rel, dtype=np.int64)
    self_vals = np.ones(num_rel, dtype=np.float32)

    rows = np.concatenate([rows, self_rows])
    cols = np.concatenate([cols, self_cols])
    vals = np.concatenate([vals, self_vals])

    # degree norm
    deg = np.bincount(rows, minlength=num_rel).astype(np.float32)
    deg[deg == 0] = 1.0
    norm = 1.0 / np.sqrt(deg[rows] * deg[cols])
    vals = vals * norm
    return np.stack([rows, cols], 0), vals


# -----------------------
# Text embeddings via hashed char n-grams
# -----------------------
def char_ngrams(s: str, n: int = 3) -> List[str]:
    s = s.lower()
    s = f"^{s}$"
    return [s[i:i+n] for i in range(max(1, len(s) - n + 1))]

class HashedTextEmbed(nn.Module):
    def __init__(self, out_dim: int, bucket_size: int = 200_003, ngram_n: int = 3):
        super().__init__()
        self.out_dim = out_dim
        self.bucket = bucket_size
        self.ngram_n = ngram_n
        self.rproj = nn.Parameter(torch.randn(self.bucket, out_dim) * 0.01, requires_grad=False)

    def forward(self, texts: List[str]) -> torch.Tensor:
        device = self.rproj.device
        out = torch.zeros((len(texts), self.out_dim), device=device)
        for i, s in enumerate(texts):
            toks = char_ngrams(s, self.ngram_n)
            idxs = [(hash(tok) % self.bucket) for tok in toks]
            if len(idxs) == 0: 
                continue
            idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
            out[i] = self.rproj[idx_t].sum(0)
        return out


# -----------------------
# Relational GNN over relation graph
# -----------------------
class RelGNN(nn.Module):
    def __init__(self, num_rel: int, dim: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(num_rel, dim)
        nn.init.xavier_uniform_(self.emb.weight)
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, edge_index: torch.LongTensor, edge_weight: torch.FloatTensor):
        x = self.emb.weight  # (R, D)
        row, col = edge_index
        for lin in self.layers:
            # X' = A_norm @ X using scatter_add
            x_agg = torch.zeros_like(x)
            x_agg.index_add_(0, row, edge_weight.unsqueeze(-1) * x[col])
            x = lin(x_agg)
            x = F.relu(x, inplace=True)
            x = self.dropout(x)
        return x  # (R, D)


# -----------------------
# Robust FusionHead (works with/without text; concat/sum)
# -----------------------
class FusionHead(nn.Module):
    def __init__(self, dim: int, mode: str = "concat", hidden: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.mode = mode
        h = hidden or dim

        # Two separate branches so shapes always match
        self.ln_concat = nn.LayerNorm(dim * 2)
        self.mlp_concat = nn.Sequential(
            nn.Linear(dim * 2, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, dim)
        )

        self.ln_single = nn.LayerNorm(dim)
        self.mlp_single = nn.Sequential(
            nn.Linear(dim, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, dim)
        )

    def forward(self, r_struct: torch.Tensor, r_text: torch.Tensor | None):
        # No text available
        if r_text is None:
            if self.mode == "concat":
                # pad with zeros to keep 2*D shape
                zero_text = torch.zeros_like(r_struct)
                fused_in = torch.cat([r_struct, zero_text], dim=-1)
                return self.mlp_concat(self.ln_concat(fused_in))
            else:
                return self.mlp_single(self.ln_single(r_struct))

        # Text present
        if self.mode == "concat":
            fused_in = torch.cat([r_struct, r_text], dim=-1)
            return self.mlp_concat(self.ln_concat(fused_in))
        else:  # "sum"
            fused_in = r_struct + r_text
            return self.mlp_single(self.ln_single(fused_in))


# -----------------------
# Triple scorer (DistMult-style)
# score(h,r,t) = <E[h], R[r], E[t]>
# -----------------------
class EntityScorer(nn.Module):
    def __init__(self, num_ent: int, dim: int, dropout: float = 0.1):
        super().__init__()
        self.ent = nn.Embedding(num_ent, dim)
        nn.init.xavier_uniform_(self.ent.weight)
        self.drop = nn.Dropout(dropout)

    def score(self, h_idx: torch.Tensor, r_vec: torch.Tensor, t_idx: torch.Tensor):
        h = self.drop(self.ent(h_idx))
        t = self.drop(self.ent(t_idx))
        if r_vec.dim() == 1:
            r_vec = r_vec.unsqueeze(0).expand(h.size(0), -1)
        return (h * r_vec * t).sum(-1)


# -----------------------
# Dataset & negative sampling
# -----------------------
class TripleDataset(Dataset):
    def __init__(self, triples_idx: List[Tuple[int,int,int]]):
        self.triples = triples_idx
    def __len__(self): return len(self.triples)
    def __getitem__(self, i): return self.triples[i]

def negative_sample(batch, num_ent: int, rng: np.random.Generator, corrupt_tail_prob=0.5):
    neg = []
    for h, r, t in batch:
        if rng.random() < corrupt_tail_prob:
            t_neg = int(rng.integers(0, num_ent))
            neg.append((h, r, t_neg))
        else:
            h_neg = int(rng.integers(0, num_ent))
            neg.append((h_neg, r, t))
    return neg


# -----------------------
# Evaluation (raw ranks)
# -----------------------
@torch.no_grad()
def evaluate(model_pack, eval_triples, ent_vocab, rel_vocab, batch_size: int = 1024,
             hits_k: Tuple[int, ...] = (1, 3, 10), device=None):
    rel_gnn, text_emb, fusion, scorer, r_text_cache = model_pack
    device = device or scorer.ent.weight.device

    # Precompute relation vectors
    r_struct = rel_gnn(*rel_gnn.cache)  # (R, D)
    if (text_emb is not None) and (r_text_cache is not None):
        r_text = text_emb(r_text_cache)
    else:
        r_text = None
    r_fused = fusion(r_struct, r_text)

    mrr_total = 0.0
    hits_counts = [0 for _ in hits_k]
    N = len(eval_triples)
    ent_all = torch.arange(len(ent_vocab), device=device)

    for side in ("tail", "head"):
        for i in range(0, N, batch_size):
            chunk = eval_triples[i:i+batch_size]
            h_idx = torch.tensor([h for h,_,_ in chunk], dtype=torch.long, device=device)
            r_idx = torch.tensor([r for _,r,_ in chunk], dtype=torch.long, device=device)
            t_idx = torch.tensor([t for _,_,t in chunk], dtype=torch.long, device=device)

            r_vec = r_fused[r_idx]  # (B,D)

            if side == "tail":
                h = scorer.ent(h_idx)           # (B,D)
                t_all = scorer.ent(ent_all)     # (E,D)
                scores = (h.unsqueeze(1) * r_vec.unsqueeze(1) * t_all.unsqueeze(0)).sum(-1)  # (B,E)
                gold = t_idx
            else:
                t = scorer.ent(t_idx)
                h_all = scorer.ent(ent_all)
                scores = (h_all.unsqueeze(0) * r_vec.unsqueeze(1) * t.unsqueeze(1)).sum(-1)  # (B,E)
                gold = h_idx

            # raw ranks
            ranks = (scores >= scores.gather(1, gold.view(-1,1))).sum(1).float()
            mrr_total += (1.0 / ranks).sum().item()
            for j, k in enumerate(hits_k):
                hits_counts[j] += (ranks <= k).sum().item()

    denom = 2.0 * N
    mrr = mrr_total / denom
    hits = [c / denom for c in hits_counts]
    return mrr, hits


# -----------------------
# Main
# -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="runs/rel_fuse")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--use_text", type=int, default=1)  # 1=on, 0=off
    ap.add_argument("--fusion", type=str, default="concat", choices=["concat","sum"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--early_stop", type=int, default=10)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--hits", type=str, default="1,3,10")
    args = ap.parse_args()

    set_seed(args.seed)
    device = device_auto()
    ensure_dir(args.out_dir)

    print(f"[{now()}] Device: {device}")
    ent_list = read_entities(os.path.join(args.data_dir, "entities.tsv"))
    rel_list_raw = read_relations(os.path.join(args.data_dir, "relations.tsv"))
    train_tr = read_triples(os.path.join(args.data_dir, "train.tsv"))
    valid_tr = read_triples(os.path.join(args.data_dir, "valid.tsv"))
    test_tr  = read_triples(os.path.join(args.data_dir, "test.tsv"))

    ent_vocab = Vocab(ent_list)
    rel_ids = [r[0] for r in rel_list_raw]
    rel_vocab = Vocab(rel_ids)

    def map_triples(triples):
        out = []
        for h, r, t in triples:
            if ent_vocab.has(h) and ent_vocab.has(t) and rel_vocab.has(r):
                out.append((ent_vocab.get(h), rel_vocab.get(r), ent_vocab.get(t)))
        return out

    train_idx = map_triples(train_tr)
    valid_idx = map_triples(valid_tr)
    test_idx  = map_triples(test_tr)
    print(f"[{now()}] Entities: {len(ent_vocab)}, Relations: {len(rel_vocab)}, Train: {len(train_idx)}, Valid: {len(valid_idx)}, Test: {len(test_idx)}")

    # Build relation graph
    edge_index_np, edge_weight_np = build_relation_graph(len(rel_vocab), train_idx)
    edge_index = torch.from_numpy(edge_index_np).to(device)
    edge_weight = torch.from_numpy(edge_weight_np).to(device)

    # Models
    dim = args.dim
    rel_gnn = RelGNN(num_rel=len(rel_vocab), dim=dim, num_layers=2, dropout=args.dropout).to(device)
    rel_gnn.cache = (edge_index, edge_weight)

    if args.use_text:
        text_embedder = HashedTextEmbed(out_dim=dim, bucket_size=200_003).to(device)
        rel_texts = []
        for rid, name, desc in rel_list_raw:
            s = " ".join([rid, name or "", desc or ""]).strip()
            rel_texts.append(s if s else rid)
        r_text_cache = rel_texts
    else:
        text_embedder = None
        r_text_cache = None

    fusion = FusionHead(dim=dim, mode=args.fusion, hidden=dim, dropout=args.dropout).to(device)
    scorer = EntityScorer(num_ent=len(ent_vocab), dim=dim, dropout=args.dropout).to(device)

    params = list(rel_gnn.parameters()) + list(fusion.parameters()) + list(scorer.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    # AMP (only for CUDA)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.amp == 1 and device.type == 'cuda'))

    train_ds = TripleDataset(train_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    # logging
    log_path = os.path.join(args.out_dir, "log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "split", "MRR"] + [f"Hits@{k}" for k in args.hits.split(",")])

    best_val = -1.0
    best_path = os.path.join(args.out_dir, "best.pt")
    patience = args.early_stop
    hits_tuple = tuple(int(k) for k in args.hits.split(","))

    print(f"[{now()}] Start training...")
    for epoch in range(1, args.epochs + 1):
        rel_gnn.train(); fusion.train(); scorer.train()
        total_loss = 0.0

        for batch in train_loader:
            # batch can be (tensor, tensor, tensor) or list of (h,r,t)
            if isinstance(batch, (list, tuple)) and len(batch) == 3 and all(hasattr(x, "shape") for x in batch):
                h_bt, r_bt, t_bt = batch
                pos = [(int(h), int(r), int(t)) for h, r, t in zip(h_bt.tolist(), r_bt.tolist(), t_bt.tolist())]
            else:
                pos = [(int(h), int(r), int(t)) for (h, r, t) in batch]

            # negatives
            rng = np.random.default_rng(args.seed + epoch)  # epoch-dependent
            neg = negative_sample(pos, len(ent_vocab), rng)

            # Precompute relation vectors once per step
            r_struct = rel_gnn(edge_index, edge_weight)  # (R, D)
            r_text = text_embedder(r_text_cache) if text_embedder is not None else None
            r_fused = fusion(r_struct, r_text)  # (R, D)

            h_pos = torch.tensor([h for h,_,_ in pos], dtype=torch.long, device=device)
            r_pos = torch.tensor([r for _,r,_ in pos], dtype=torch.long, device=device)
            t_pos = torch.tensor([t for _,_,t in pos], dtype=torch.long, device=device)

            h_neg = torch.tensor([h for h,_,_ in neg], dtype=torch.long, device=device)
            r_neg = torch.tensor([r for _,r,_ in neg], dtype=torch.long, device=device)
            t_neg = torch.tensor([t for _,_,t in neg], dtype=torch.long, device=device)

            amp_ctx = torch.amp.autocast('cuda', enabled=(args.amp == 1 and device.type == 'cuda'))
            with amp_ctx:
                s_pos = scorer.score(h_pos, r_fused[r_pos], t_pos)
                s_neg = scorer.score(h_neg, r_fused[r_neg], t_neg)
                y = torch.ones_like(s_pos)
                loss = F.margin_ranking_loss(s_pos, s_neg, y, margin=1.0)

            opt.zero_grad(set_to_none=True)
            if args.amp == 1 and device.type == 'cuda':
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            total_loss += loss.item() * len(pos)

        avg_loss = total_loss / max(1, len(train_ds))

        # Eval
        rel_gnn.eval(); fusion.eval(); scorer.eval()
        mrr_v, hits_v = evaluate(
            (rel_gnn, text_embedder, fusion, scorer, r_text_cache),
            valid_idx, ent_vocab, rel_vocab, hits_k=hits_tuple, device=device
        )
        mrr_t, hits_t = evaluate(
            (rel_gnn, text_embedder, fusion, scorer, r_text_cache),
            test_idx, ent_vocab, rel_vocab, hits_k=hits_tuple, device=device
        )

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([epoch, "valid", f"{mrr_v:.6f}"] + [f"{h:.6f}" for h in hits_v])
            w.writerow([epoch, "test",  f"{mrr_t:.6f}"] + [f"{h:.6f}" for h in hits_t])

        print(f"[{now()}] epoch {epoch:03d} | loss {avg_loss:.4f} | "
              f"valid MRR {mrr_v:.4f}, H@{hits_tuple} {[round(x,4) for x in hits_v]} | "
              f"test MRR {mrr_t:.4f}")

        # early stopping
        if mrr_v > best_val + 1e-6:
            best_val = mrr_v
            torch.save({
                "epoch": epoch,
                "rel_gnn": rel_gnn.state_dict(),
                "fusion": fusion.state_dict(),
                "scorer": scorer.state_dict(),
                "args": vars(args),
                "ent_list": ent_vocab.itos,
                "rel_list": rel_ids,
            }, best_path)
            patience = args.early_stop
        else:
            patience -= 1
            if patience <= 0:
                print(f"[{now()}] Early stop at epoch {epoch}. Best valid MRR={best_val:.4f}")
                break

    print(f"[{now()}] Training done. Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()

