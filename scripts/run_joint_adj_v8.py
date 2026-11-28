#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并形容词(fscbm) + v8 概念向量的 RoBERTa JOINT 训练。

方案：把现有 ACCM JOINT（RoBERTa 学生拟合 v8 26 概念 + 任务头，loss=BCE_task+0.20*BCE_concept）
扩展为拟合「132 形容词 P3 + 26 v8 = 158 维」合并教师。

架构（对齐 ACCM_Independent_vs_Joint 的 JointModel）：
  RoBERTa → [CLS](768) → 概念头 Linear(768,158) → sigmoid → 任务头 Linear(158,128)→GELU→Dropout→Linear(128,1)
  损失 = BCE_task + 0.20 * BCE_concept_158d（概念目标全为 0-1，BCEWithLogits）

教师信号：
  - 形容词 = fscbm concept_train/test_v2_3level.json 的 "concept" 字段（132 维 = P3 实施概率，0-1）
  - v8     = items_v8_..._matrix.csv 的 26 维 p_yes（0-1）
  两者按 content 校验对齐后拼接为 158 维。

用法（本机 toxicnew）：
  python scripts/run_joint_adj_v8.py --model_path d:/models/chinese-roberta-wwm-ext --seed 0
  python scripts/run_joint_adj_v8.py --model_path d:/models/chinese-roberta-wwm-ext --seeds 0,1,2

对照（纯 v8 JOINT，概念头=26）可加 --no_adj；纯微调 direct 见 train_pure_mlp.py。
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
    """载入并拼接两个概念向量，返回 (contents, toxics, teacher[N,158])。校验 content 对齐。"""
    f = json.load(open(fscbm_json, encoding="utf-8"))
    rows = list(csv.DictReader(open(v8_csv, encoding="utf-8-sig")))
    assert len(f) == len(rows), f"行数不一致 {len(f)} vs {len(rows)}"
    v8_cols = [c for c in rows[0].keys() if c not in ("id", "toxic", "content")]
    contents, toxics, teacher = [], [], []
    for fi, r in zip(f, rows):
        assert fi["content"] == r["content"], "content 不对齐，拒绝拼接"
        assert int(fi["toxic"]) == int(r["toxic"]), "toxic 不对齐，拒绝拼接"
        adj = np.asarray(fi["concept"], dtype=np.float32)          # 132 维 P3
        v8 = np.asarray([float(r[c]) for c in v8_cols], dtype=np.float32)  # 26 维
        teacher.append(np.concatenate([adj, v8]))
        contents.append(fi["content"]); toxics.append(int(fi["toxic"]))
    return contents, np.asarray(toxics), np.stack(teacher)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--fscbm_dir", default="d:/fscbm/data/processed/TOXICN/glm-4-9b-chat")
    ap.add_argument("--v8_dir", default="d:/twtemp/data/processed/TOXICN/v8_glm-4-9b-chat")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default=None, help="逗号分隔多种子")
    ap.add_argument("--no_adj", action="store_true", help="对照：只用 v8 26 维（纯 JOINT）")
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
    tr_c, tr_y, tr_teacher = load_teacher(
        fscbm_dir / "concept_train_glm-4-9b-chat_v2_3level.json",
        v8_dir / "items_v8_glm-4-9b-chat_train_matrix.csv")
    te_c, te_y, te_teacher = load_teacher(
        fscbm_dir / "concept_test_glm-4-9b-chat_v2_3level.json",
        v8_dir / "items_v8_glm-4-9b-chat_test_matrix.csv")
    n_adj = 132
    if args.no_adj:
        tr_teacher = tr_teacher[:, n_adj:]  # 只用 v8
        te_teacher = te_teacher[:, n_adj:]
    n_concept = tr_teacher.shape[1]
    print(f"train {len(tr_c)} test {len(te_c)}  教师概念维数={n_concept}"
          f"（{'纯v8' if args.no_adj else '形容词132+v8' + str(n_concept-132)}）")

    ensure_safetensors(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    class JointModel(nn.Module):
        def __init__(self, backbone, n_conc):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(backbone, local_files_only=True)
            h = self.encoder.config.hidden_size
            self.concept_head = nn.Linear(h, n_conc)
            self.task_head = nn.Sequential(nn.Linear(n_conc, 128), nn.GELU(),
                                           nn.Dropout(0.15), nn.Linear(128, 1))
        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
            c_logits = self.concept_head(h)
            c_prob = torch.sigmoid(c_logits)
            return self.task_head(c_prob).squeeze(-1), c_logits

    class DS(Dataset):
        def __init__(self, texts, y, teacher):
            self.texts, self.y, self.t = texts, y, teacher
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, i):
            return self.texts[i], self.y[i], self.t[i]

    def collate(batch):
        texts = [b[0] for b in batch]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=args.max_len,
                        return_tensors="pt")
        return (enc, torch.tensor([b[1] for b in batch], dtype=torch.float32),
                torch.tensor(np.stack([b[2] for b in batch]), dtype=torch.float32))

    tr_i, va_i = next(StratifiedShuffleSplit(1, test_size=args.val_frac, random_state=args.seed)
                      .split(np.zeros(len(tr_y)), tr_y))
    dl_tr = DataLoader(DS([tr_c[i] for i in tr_i], tr_y[tr_i], tr_teacher[tr_i]),
                       batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dl_va = DataLoader(DS([tr_c[i] for i in va_i], tr_y[va_i], tr_teacher[va_i]),
                       batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate)
    dl_te = DataLoader(DS(te_c, te_y, te_teacher), batch_size=args.batch_size * 2,
                       shuffle=False, collate_fn=collate)

    def run_seed(seed):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        model = JointModel(model_dir, n_concept).to(device)
        no_decay = ("bias", "LayerNorm.weight")
        opt = torch.optim.AdamW(
            [{"params": [p for n_, p in model.named_parameters() if not any(nd in n_ for nd in no_decay)], "weight_decay": 0.01},
             {"params": [p for n_, p in model.named_parameters() if any(nd in n_ for nd in no_decay)], "weight_decay": 0.0}],
            lr=args.lr)
        steps = len(dl_tr) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        bce = nn.functional.binary_cross_entropy_with_logits
        best_val, best_sd, patience = -1.0, None, 0
        for ep in range(1, args.epochs + 1):
            model.train()
            for enc, y, c in dl_tr:
                enc = {k: v.to(device) for k, v in enc.items()}
                y, c = y.to(device), c.to(device)
                opt.zero_grad()
                tl, cl = model(enc["input_ids"], enc["attention_mask"])
                loss = bce(tl, y) + args.concept_weight * bce(cl, c)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            model.eval()
            vp, vl = [], []
            with torch.no_grad():
                for enc, y, _ in dl_va:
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
            for enc, y, _ in dl_te:
                enc = {k: v.to(device) for k, v in enc.items()}
                tl, _ = model(enc["input_ids"], enc["attention_mask"])
                tp_.extend(torch.sigmoid(tl).cpu().numpy()); tl_.extend(y.numpy())
        p, y = np.asarray(tp_), np.asarray(tl_)
        pred = (p >= 0.5).astype(int)
        return {
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
            "toxic_f1": f1_score(y, pred, pos_label=1, zero_division=0),
            "acc": accuracy_score(y, pred), "auc": roc_auc_score(y, p),
        }

    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed]
    results = []
    for s in seeds:
        r = run_seed(s)
        results.append(r)
        print(f"  seed={s}: macro={r['macro_f1']:.4f} weighted={r['weighted_f1']:.4f} "
              f"toxicF1={r['toxic_f1']:.4f} AUC={r['auc']:.4f}")
    ms = [r["macro_f1"] for r in results]
    print(f"\n合并 JOINT（{'纯v8' if args.no_adj else '形容词+v8'}）: "
          f"macroF1 mean={np.mean(ms):.4f} ± {np.std(ms):.4f}")


if __name__ == "__main__":
    main()
