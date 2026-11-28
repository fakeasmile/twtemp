#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交叉注意力概念融合 JOINT（形容词 × v8 交互，替代直接拼接）。

架构：
  RoBERTa → [CLS](768)
    ├─ adj_head Linear(768,132) → p_adj（预测 132 形容词 P3，教师 fscbm "concept" 字段）
    └─ v8_head  Linear(768,26)  → p_v8 （预测 26 个 v8 概念）
  两路概念各乘可学习概念 embedding 形成 token 序列：
    A = [p_adj_i · E_adj_i]  (132, d)
    B = [p_v8_j · E_v8_j]    (26, d)
  双向交叉注意力（互相关注）：
    A_ctx = CrossAttn(Q=A, K=B, V=B)   # 形容词 attend 行为
    B_ctx = CrossAttn(Q=B, K=A, V=A)   # 行为 attend 形容词
  融合：cat[mean(A_ctx), mean(B_ctx)] → Linear(2d,128)→GELU→Dropout→Linear(128,1)

损失 = BCE_task + 0.20 * BCE_concept（概念目标 = [132 形容词 P3; 26 v8]，全 0-1）

用法（本机 toxicnew）：
  python scripts/run_crossattn_adj_v8.py --model_path d:/models/chinese-roberta-wwm-ext --seed 0
"""

import os
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np


def ensure_safetensors(model_path):
    p = Path(model_path)
    if not p.is_dir():
        return
    if (p / "model.safetensors").exists() or not (p / "pytorch_model.bin").exists():
        return
    import torch
    from safetensors.torch import save_file
    print(f"[convert] {p / 'pytorch_model.bin'} -> model.safetensors（一次性）")
    sd = torch.load(p / "pytorch_model.bin", map_location="cpu", weights_only=True)
    save_file({k: v.clone().contiguous() for k, v in sd.items()}, str(p / "model.safetensors"))


def load_teacher(fscbm_json, v8_csv):
    f = json.load(open(fscbm_json, encoding="utf-8"))
    rows = list(csv.DictReader(open(v8_csv, encoding="utf-8-sig")))
    assert len(f) == len(rows), f"行数不一致 {len(f)} vs {len(rows)}"
    v8_cols = [c for c in rows[0].keys() if c not in ("id", "toxic", "content")]
    contents, toxics, adj_mat, v8_mat = [], [], [], []
    for fi, r in zip(f, rows):
        assert fi["content"] == r["content"], "content 不对齐"
        assert int(fi["toxic"]) == int(r["toxic"]), "toxic 不对齐"
        adj_mat.append(np.asarray(fi["concept"], dtype=np.float32))
        v8_mat.append(np.asarray([float(r[c]) for c in v8_cols], dtype=np.float32))
        contents.append(fi["content"]); toxics.append(int(fi["toxic"]))
    return contents, np.asarray(toxics), np.stack(adj_mat), np.stack(v8_mat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--fscbm_dir", default="d:/fscbm/data/processed/TOXICN/glm-4-9b-chat")
    ap.add_argument("--v8_dir", default="d:/twtemp/data/processed/TOXICN/v8_glm-4-9b-chat")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default=None)
    ap.add_argument("--d_model", type=int, default=64, help="概念 embedding 维度")
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--concept_weight", type=float, default=0.20)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--early_stop", type=int, default=3)
    args = ap.parse_args()

    model_dir = Path(args.model_path)
    if not model_dir.is_dir():
        raise SystemExit(f"--model_path 必须是本地目录: {model_dir}")

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
    from sklearn.model_selection import StratifiedShuffleSplit
    from tqdm import tqdm

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fscbm_dir = Path(args.fscbm_dir); v8_dir = Path(args.v8_dir)
    tr_c, tr_y, tr_adj, tr_v8 = load_teacher(
        fscbm_dir / "concept_train_glm-4-9b-chat_v2_3level.json",
        v8_dir / "items_v8_glm-4-9b-chat_train_matrix.csv")
    te_c, te_y, te_adj, te_v8 = load_teacher(
        fscbm_dir / "concept_test_glm-4-9b-chat_v2_3level.json",
        v8_dir / "items_v8_glm-4-9b-chat_test_matrix.csv")
    n_adj, n_v8 = tr_adj.shape[1], tr_v8.shape[1]
    print(f"train {len(tr_c)} test {len(te_c)}  形容词={n_adj} v8={n_v8}  d={args.d_model}")

    ensure_safetensors(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    class CrossAttnJoint(nn.Module):
        def __init__(self, backbone, n_adj, n_v8, d, n_heads):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(backbone, local_files_only=True)
            h = self.encoder.config.hidden_size
            self.adj_head = nn.Linear(h, n_adj)
            self.v8_head = nn.Linear(h, n_v8)
            self.adj_emb = nn.Parameter(torch.randn(n_adj, d) * 0.02)
            self.v8_emb = nn.Parameter(torch.randn(n_v8, d) * 0.02)
            self.attn_a2b = nn.MultiheadAttention(d, n_heads, batch_first=True)
            self.attn_b2a = nn.MultiheadAttention(d, n_heads, batch_first=True)
            self.task_head = nn.Sequential(nn.Linear(2 * d, 128), nn.GELU(),
                                           nn.Dropout(0.15), nn.Linear(128, 1))

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
            adj_logits = self.adj_head(h)   # [B, n_adj]
            v8_logits = self.v8_head(h)     # [B, n_v8]
            p_adj = torch.sigmoid(adj_logits)
            p_v8 = torch.sigmoid(v8_logits)
            A = p_adj.unsqueeze(-1) * self.adj_emb.unsqueeze(0)  # [B, n_adj, d]
            B = p_v8.unsqueeze(-1) * self.v8_emb.unsqueeze(0)    # [B, n_v8, d]
            A_ctx, _ = self.attn_a2b(A, B, B)  # 形容词 attend 行为
            B_ctx, _ = self.attn_b2a(B, A, A)  # 行为 attend 形容词
            fused = torch.cat([A_ctx.mean(dim=1), B_ctx.mean(dim=1)], dim=-1)  # [B, 2d]
            task = self.task_head(fused).squeeze(-1)
            return task, torch.cat([adj_logits, v8_logits], dim=-1)

    class DS(Dataset):
        def __init__(self, texts, y, adj, v8):
            self.texts, self.y, self.adj, self.v8 = texts, y, adj, v8
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, i):
            return self.texts[i], self.y[i], self.adj[i], self.v8[i]

    def collate(batch):
        enc = tokenizer([b[0] for b in batch], padding=True, truncation=True,
                        max_length=args.max_len, return_tensors="pt")
        return (enc, torch.tensor([b[1] for b in batch], dtype=torch.float32),
                torch.tensor(np.stack([b[2] for b in batch]), dtype=torch.float32),
                torch.tensor(np.stack([b[3] for b in batch]), dtype=torch.float32))

    tr_i, va_i = next(StratifiedShuffleSplit(1, test_size=args.val_frac, random_state=args.seed)
                      .split(np.zeros(len(tr_y)), tr_y))
    dl_tr = DataLoader(DS([tr_c[i] for i in tr_i], tr_y[tr_i], tr_adj[tr_i], tr_v8[tr_i]),
                       batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dl_va = DataLoader(DS([tr_c[i] for i in va_i], tr_y[va_i], tr_adj[va_i], tr_v8[va_i]),
                       batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate)
    dl_te = DataLoader(DS(te_c, te_y, te_adj, te_v8), batch_size=args.batch_size * 2,
                       shuffle=False, collate_fn=collate)

    def run_seed(seed):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        model = CrossAttnJoint(model_dir, n_adj, n_v8, args.d_model, args.n_heads).to(device)
        no_decay = ("bias", "LayerNorm.weight")
        opt = torch.optim.AdamW(
            [{"params": [p for n_, p in model.named_parameters() if not any(nd in n_ for nd in no_decay)], "weight_decay": 0.01},
             {"params": [p for n_, p in model.named_parameters() if any(nd in n_ for nd in no_decay)], "weight_decay": 0.0}],
            lr=args.lr)
        steps = len(dl_tr) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        bce = nn.functional.binary_cross_entropy_with_logits
        best_val, best_sd, patience = -1.0, None, 0
        for ep in tqdm(range(1, args.epochs + 1), desc="epoch", dynamic_ncols=True):
            model.train()
            pbar = tqdm(dl_tr, desc=f"  train ep{ep}", leave=False, dynamic_ncols=True)
            run_loss, probs, ys = 0.0, [], []
            for enc, y, adj, v8 in pbar:
                enc = {k: v.to(device) for k, v in enc.items()}
                y, adj, v8 = y.to(device), adj.to(device), v8.to(device)
                opt.zero_grad()
                tl, cl = model(enc["input_ids"], enc["attention_mask"])
                concept_tgt = torch.cat([adj, v8], dim=-1)
                loss = bce(tl, y) + args.concept_weight * bce(cl, concept_tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
                run_loss += loss.item()
                probs.extend(torch.sigmoid(tl).detach().cpu().numpy()); ys.extend(y.cpu().numpy())
                pbar.set_postfix(loss=f"{loss.item():.3f}",
                                 F1=f"{f1_score(ys, np.asarray(probs) >= 0.5, average='macro', zero_division=0):.4f}")
            model.eval()
            vp, vl = [], []
            with torch.no_grad():
                for enc, y, _, _ in dl_va:
                    enc = {k: v.to(device) for k, v in enc.items()}
                    tl, _ = model(enc["input_ids"], enc["attention_mask"])
                    vp.extend(torch.sigmoid(tl).cpu().numpy()); vl.extend(y.numpy())
            vf = f1_score(vl, np.asarray(vp) >= 0.5, average="macro", zero_division=0)
            if vf > best_val:
                best_val, patience = vf, 0
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= args.early_stop:
                    break
        model.load_state_dict(best_sd); model.eval()
        tp_, tl_ = [], []
        with torch.no_grad():
            for enc, y, _, _ in tqdm(dl_te, desc="  test", leave=False):
                enc = {k: v.to(device) for k, v in enc.items()}
                tl, _ = model(enc["input_ids"], enc["attention_mask"])
                tp_.extend(torch.sigmoid(tl).cpu().numpy()); tl_.extend(y.numpy())
        p, y = np.asarray(tp_), np.asarray(tl_)
        pred = (p >= 0.5).astype(int)
        return {"macro_f1": f1_score(y, pred, average="macro", zero_division=0),
                "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
                "toxic_f1": f1_score(y, pred, pos_label=1, zero_division=0),
                "acc": accuracy_score(y, pred), "auc": roc_auc_score(y, p)}

    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed]
    results = []
    for s in seeds:
        r = run_seed(s)
        results.append(r)
        print(f"  seed={s}: macro={r['macro_f1']:.4f} weighted={r['weighted_f1']:.4f} "
              f"toxicF1={r['toxic_f1']:.4f} AUC={r['auc']:.4f}")
    ms = [r["macro_f1"] for r in results]
    print(f"\n交叉注意力融合 JOINT: macroF1 mean={np.mean(ms):.4f} ± {np.std(ms):.4f}")


if __name__ == "__main__":
    main()
