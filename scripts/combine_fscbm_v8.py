# -*- coding: utf-8 -*-
"""结合 fscbm（形容词词典）与 v8（非形容词维度）概念向量的下游训练脚本。

组合方式：
  - fscbm 形容词概念（132 个 × 三级 Likert）→ 396 维等级特征 [P3实施; P2涉及; SNR加权差值]，
    作为门控 MLP 的「主通道」（沿用 ACV-FSCBM 论文 2.3 节的门控 + SNR 加权）。
  - v8 非形容词概念（26 维 p_yes）→ 作为门控 MLP 的「summary 通道」（不门控，直接拼接）。
  - 最终特征 = 396 + 26 = 422 维，输入 GatedConceptClassifier(n_concepts=132, n_summary=26)。

对齐保证：脚本显式校验 fscbm 与 v8 的 content 逐条一致后才按位置拼接，不一致即报错退出。

输入（默认路径）：
  fscbm:  d:/fscbm/data/processed/TOXICN/glm-4-9b-chat/concept_{train,test}_glm-4-9b-chat_v2_3level.json
  v8:     d:/twtemp/data/processed/TOXICN/v8_glm-4-9b-chat/items_v8_glm-4-9b-chat_{train,test}_matrix.csv

用法（本机 toxicnew）：
  python scripts/combine_fscbm_v8.py --seed 729
  python scripts/combine_fscbm_v8.py --seeds 4468,729,1196
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# ============================ 数据加载 ============================
def load_fscbm(json_path):
    data = json.load(open(json_path, encoding="utf-8"))
    contents = [x["content"] for x in data]
    toxics = [int(x["toxic"]) for x in data]
    level_probs = [x["level_probs"] for x in data]  # 132 × [P1,P2,P3]
    return contents, toxics, level_probs


def load_v8(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    contents = [r["content"] for r in rows]
    toxics = [int(r["toxic"]) for r in rows]
    concept_cols = [c for c in rows[0].keys() if c not in ("id", "toxic", "content")]
    mat = np.array([[float(r[c]) for c in concept_cols] for r in rows], dtype=np.float32)
    return contents, toxics, mat, concept_cols


# ============================ fscbm 特征构造（复刻 train_acv_fscbm.py） ============================
def compute_concept_snr(level_probs, toxics, n_concepts):
    toxic_idx = [i for i, t in enumerate(toxics) if t == 1]
    nt_idx = [i for i, t in enumerate(toxics) if t == 0]
    snr = np.zeros(n_concepts)
    for ci in range(n_concepts):
        tc = [level_probs[i][ci][2] - level_probs[i][ci][1] for i in toxic_idx]
        nc = [level_probs[i][ci][2] - level_probs[i][ci][1] for i in nt_idx]
        snr[ci] = (np.mean(tc) - np.mean(nc)) / (np.std(tc + nc) + 1e-8)
    return snr


def build_fscbm_features(level_probs, snr_weights, use_snr=True):
    n_samples, n_concepts = len(level_probs), len(level_probs[0])
    p3 = np.zeros((n_samples, n_concepts)); p2 = np.zeros((n_samples, n_concepts))
    for si, lp in enumerate(level_probs):
        for ci in range(n_concepts):
            p3[si, ci] = lp[ci][2]; p2[si, ci] = lp[ci][1]
    diff = p3 - p2
    if use_snr:
        w = np.where(snr_weights >= 0, snr_weights + 0.01, snr_weights - 0.01)
        diff = diff * w
    return np.concatenate([p3, p2, diff], axis=1).astype(np.float32)  # 396 维


# ============================ 门控分类器（复刻 gated_classifier.py） ============================
class GatedConceptClassifier(nn.Module):
    def __init__(self, n_concepts, dropout_rate=0.5, hidden_features=96,
                 n_summary=0, n_main_channels=3, use_gate=True):
        super().__init__()
        self.main_dim = n_concepts * n_main_channels
        self.use_gate = use_gate
        if use_gate:
            self.gate_layer = nn.Linear(self.main_dim, self.main_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(self.main_dim + n_summary, hidden_features)
        self.fc2 = nn.Linear(hidden_features, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        main, summary = x[:, :self.main_dim], x[:, self.main_dim:]
        if self.use_gate:
            main = main * torch.sigmoid(self.gate_layer(main))
        h = self.relu(self.fc1(self.dropout(torch.cat([main, summary], dim=1))))
        return self.fc2(self.dropout(h))


# ============================ 训练（复刻 train_acv_fscbm.py 的 train_one_seed） ============================
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def train_one_seed(train_X, train_y, test_X, test_y, n_concepts, n_summary, seed,
                   batch_size=16, epochs=200, label_smoothing=0.05,
                   use_ema=True, ema_decay=0.999, max_lr=1e-3, pct_start=0.2,
                   div_factor=25.0, final_div_factor=1e4, patience=20,
                   dropout_rate=0.5, hidden_features=96, use_gate=True):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_X, va_X, tr_y, va_y = train_test_split(
        train_X, train_y, test_size=0.2, stratify=train_y, random_state=seed)
    tr_X, va_X = torch.tensor(tr_X), torch.tensor(va_X)
    tr_y, va_y = torch.tensor(tr_y), torch.tensor(va_y)
    tr_loader = DataLoader(TensorDataset(tr_X, tr_y), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_X, va_y), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(torch.tensor(test_X), torch.tensor(test_y)),
                             batch_size=batch_size)

    model = GatedConceptClassifier(n_concepts, dropout_rate, hidden_features,
                                   n_summary, 3, use_gate).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    opt = optim.AdamW(model.parameters(), lr=max_lr / div_factor)
    steps = len(tr_loader) * epochs
    sch = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, total_steps=steps, pct_start=pct_start,
        anneal_strategy="cos", div_factor=div_factor, final_div_factor=final_div_factor)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay)) if use_ema else None

    best_val, best_sd, no_imp = 0.0, None, 0
    for ep in tqdm(range(epochs), desc=f"seed {seed}"):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(); out = model(bx)
            loss = criterion(out, by)
            loss.backward(); opt.step(); sch.step()
            if ema is not None:
                ema.update_parameters(model)
        ev = ema if ema is not None else model
        ev.eval()
        vp, vl = [], []
        with torch.no_grad():
            for bx, by in va_loader:
                vp.extend(torch.argmax(ev(bx.to(device)), 1).cpu().numpy())
                vl.extend(by.numpy())
        vf = f1_score(vl, vp, average="weighted")
        if vf > best_val:
            best_val = vf; no_imp = 0
            src = ema.module if ema is not None else model
            best_sd = {k: v.clone() for k, v in src.state_dict().items()}
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    model.load_state_dict(best_sd); model.eval()
    ap, al = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            ap.extend(torch.argmax(model(bx.to(device)), 1).cpu().numpy())
            al.extend(by.numpy())
    return {
        "macro_f1": f1_score(al, ap, average="macro"),
        "weighted_f1": f1_score(al, ap, average="weighted"),
        "toxic_f1": f1_score(al, ap, average="binary"),
        "acc": accuracy_score(al, ap),
        "precision_macro": precision_score(al, ap, average="macro", zero_division=0),
        "recall_macro": recall_score(al, ap, average="macro", zero_division=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fscbm_dir", default="d:/fscbm/data/processed/TOXICN/glm-4-9b-chat")
    ap.add_argument("--v8_dir", default="d:/twtemp/data/processed/TOXICN/v8_glm-4-9b-chat")
    ap.add_argument("--seed", type=int, default=729)
    ap.add_argument("--seeds", type=str, default=None, help="逗号分隔多种子，如 4468,729,1196")
    ap.add_argument("--no_gate", action="store_true")
    ap.add_argument("--no_snr", action="store_true")
    args = ap.parse_args()

    fscbm_dir = Path(args.fscbm_dir); v8_dir = Path(args.v8_dir)

    # 加载 train/test
    f_tr_c, f_tr_y, f_tr_lp = load_fscbm(fscbm_dir / "concept_train_glm-4-9b-chat_v2_3level.json")
    f_te_c, f_te_y, f_te_lp = load_fscbm(fscbm_dir / "concept_test_glm-4-9b-chat_v2_3level.json")
    v_tr_c, v_tr_y, v_tr_mat, v_cols = load_v8(v8_dir / "items_v8_glm-4-9b-chat_train_matrix.csv")
    v_te_c, v_te_y, v_te_mat, _ = load_v8(v8_dir / "items_v8_glm-4-9b-chat_test_matrix.csv")

    # 对齐校验（按位置拼接的前提）
    assert f_tr_c == v_tr_c, "train content 顺序不一致，拒绝拼接"
    assert f_te_c == v_te_c, "test content 顺序不一致，拒绝拼接"
    assert f_tr_y == v_tr_y and f_te_y == v_te_y, "toxic 标签不一致，拒绝拼接"
    print(f">>> 对齐校验通过：train={len(f_tr_c)} test={len(f_te_c)} "
          f"形容词={len(f_tr_lp[0])} v8维度={v_tr_mat.shape[1]}")

    # fscbm 396 维 + SNR
    n_concepts = len(f_tr_lp[0])
    snr = compute_concept_snr(f_tr_lp, f_tr_y, n_concepts)
    f_tr_feat = build_fscbm_features(f_tr_lp, snr, use_snr=not args.no_snr)
    f_te_feat = build_fscbm_features(f_te_lp, snr, use_snr=not args.no_snr)

    # 拼接 v8 26 维（summary 通道）
    X_tr = np.concatenate([f_tr_feat, v_tr_mat], axis=1)
    X_te = np.concatenate([f_te_feat, v_te_mat], axis=1)
    y_tr = np.array(f_tr_y); y_te = np.array(f_te_y)
    print(f">>> 结合特征：{X_tr.shape[1]} 维 = fscbm {f_tr_feat.shape[1]} + v8 {v_tr_mat.shape[1]}")

    # 训练时用 X_tr 内部 8:2 划分；最终 test 用官方 test
    # 注意：fscbm 原流程 train_one_seed 在「训练集」上再做 8:2，最后在 test 上报告。
    # 这里为了与 fscbm 完全一致，先在 train 内部选 val，再在 test 上评。
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed]
    results = []
    for seed in seeds:
        # train(9600) 内部 8:2 划分做早停，test(2411) 最终只评一次
        r = train_one_seed(X_tr, y_tr, X_te, y_te, n_concepts, v_tr_mat.shape[1], seed,
                           use_gate=not args.no_gate)
        results.append(r)
        print(f"  seed={seed}: macro={r['macro_f1']:.4f} weighted={r['weighted_f1']:.4f} "
              f"toxicF1={r['toxic_f1']:.4f} acc={r['acc']:.4f}")

    ms = [r["macro_f1"] for r in results]
    ws = [r["weighted_f1"] for r in results]
    print(f"\n{'='*60}")
    print(f"  结合模型（fscbm形容词396 + v8非形容词26 = 422维）")
    print(f"  macro_f1   mean={np.mean(ms):.4f} ± {np.std(ms):.4f}")
    print(f"  weighted_f1 mean={np.mean(ws):.4f} ± {np.std(ws):.4f}")


if __name__ == "__main__":
    main()
