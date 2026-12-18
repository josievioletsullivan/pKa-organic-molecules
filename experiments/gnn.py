"""Train the site GNN on the same splits as experiments.baselines.

Usage: python -m experiments.gnn [--seeds 3] [--epochs 150]
Appends GNN rows to results/gnn.csv.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from experiments.baselines import SEED, metrics
from pka.data import load
from pka.gnn import SiteGNN, collate, mol_to_graph

OUT = Path(__file__).resolve().parent.parent / "results"


def train_one(train_g, y_tr, val_g, y_val, seed, epochs, batch=64, lr=1e-3, **model_kw):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = y_tr.mean(), y_tr.std()
    model = SiteGNN(**model_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    yt = torch.tensor((y_tr - mu) / sd, dtype=torch.float32)
    best, best_state = np.inf, None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(train_g))
        for k in range(0, len(perm), batch):
            idx = perm[k : k + batch]
            if len(idx) < 2:
                continue
            out = model(*collate([train_g[i] for i in idx]))
            loss = torch.nn.functional.mse_loss(out, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            p = predict(model, val_g, mu, sd)
            mae = np.abs(p - y_val).mean()
            if mae < best:
                best, best_state = mae, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, mu, sd


@torch.no_grad()
def predict(model, graphs, mu, sd, batch=256):
    model.eval()
    out = [model(*collate(graphs[k : k + batch])).numpy() for k in range(0, len(graphs), batch)]
    return np.concatenate(out) * sd + mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=150)
    args = ap.parse_args()
    torch.set_num_threads(4)

    df, X = load("train")
    g_all = [mol_to_graph(m, s) for m, s in zip(df.mol, df.site)]
    tests = {k: load(k)[0] for k in ("novartis", "literature")}
    rows = []
    splits = {
        "random": ShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED),
        "scaffold": GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED),
    }
    for split_name, splitter in splits.items():
        tr_idx, te_idx = next(splitter.split(X, groups=df.scaffold.values))
        rng = np.random.default_rng(SEED)
        val_mask = rng.random(len(tr_idx)) < 0.1
        fit_idx, val_idx = tr_idx[~val_mask], tr_idx[val_mask]
        preds = []
        for s in range(args.seeds):
            t0 = time.time()
            m, mu, sd = train_one([g_all[i] for i in fit_idx], df.pka.values[fit_idx], [g_all[i] for i in val_idx], df.pka.values[val_idx], s, args.epochs)
            p = predict(m, [g_all[i] for i in te_idx], mu, sd)
            preds.append(p)
            print(f"{split_name} seed {s}: MAE {np.abs(p - df.pka.values[te_idx]).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
            if split_name == "random":
                # also score external sets with a model trained on the random-split training part
                for tname, tdf in tests.items():
                    tg = [mol_to_graph(mm, ss) for mm, ss in zip(tdf.mol, tdf.site)]
                    tests[tname] = tdf.assign(**{f"gnn{s}": predict(m, tg, mu, sd)})
        y = df.pka.values[te_idx]
        rows.append(dict(eval=split_name, model="gnn_single (seed 0)", **metrics(y, preds[0])))
        rows.append(dict(eval=split_name, model=f"gnn_ensemble{args.seeds}", **metrics(y, np.mean(preds, axis=0))))
    for tname, tdf in tests.items():
        p = tdf[[f"gnn{s}" for s in range(args.seeds)]].mean(axis=1).values
        rows.append(dict(eval=tname, model=f"gnn_ensemble{args.seeds} (trained on random-split 80%)", **metrics(tdf.pka.values, p)))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "gnn.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
