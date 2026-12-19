"""Train the GNN ensemble used by the app on all aqueous data (train + both external sets).

Usage: python -m experiments.train_final_gnn [--seeds 5]
Writes models/gnn_aqueous.pt.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.gnn import train_one
from pka.data import load
from pka.gnn import mol_to_graph

OUT = Path(__file__).resolve().parent.parent / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    args = ap.parse_args()
    torch.set_num_threads(4)
    df = pd.concat([load(k)[0] for k in ("train", "novartis", "literature")], ignore_index=True)
    graphs = [mol_to_graph(m, s) for m, s in zip(df.mol, df.site)]
    y = df.pka.values
    members = []
    for s in range(args.seeds):
        val = np.random.default_rng(100 + s).random(len(df)) < 0.1
        fit_idx, val_idx = np.where(~val)[0], np.where(val)[0]
        model, mu, sd = train_one([graphs[i] for i in fit_idx], y[fit_idx], [graphs[i] for i in val_idx], y[val_idx], s, args.epochs)
        members.append(dict(state=model.state_dict(), mu=float(mu), sd=float(sd)))
        print(f"seed {s} done", flush=True)
    OUT.mkdir(exist_ok=True)
    torch.save(dict(members=members, n_train=len(df)), OUT / "gnn_aqueous.pt")
    print(f"saved {len(members)} members trained on {len(df)} sites")


if __name__ == "__main__":
    main()
