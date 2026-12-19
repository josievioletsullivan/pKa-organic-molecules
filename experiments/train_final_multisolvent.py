"""Train the water + DMSO GNN ensemble used by the app, on all aqueous sites (train + both external
sets) and all DMSO sites.

Labels are standardized per solvent, (y - mu_s) / sd_s, as in experiments.multisolvent's
gnn_joint_norm; the checkpoint stores mu_s and sd_s so predictions can be mapped back.

Usage: python -m experiments.train_final_multisolvent [--seeds 5]
Writes models/gnn_multisolvent.pt.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.gnn import train_one
from pka.data import load
from pka.dmso import load_dmso
from pka.gnn import SOLVENTS, mol_to_graph

OUT = Path(__file__).resolve().parent.parent / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--out", default=str(OUT / "gnn_multisolvent.pt"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    aq = pd.concat([load(k)[0] for k in ("train", "novartis", "literature")], ignore_index=True)
    dm = load_dmso()
    df = pd.concat([aq, dm], ignore_index=True)
    graphs = [mol_to_graph(m, s, solv) for m, s, solv in zip(df.mol, df.site, df.solvent)]
    scale = {k: (float(g.pka.mean()), float(g.pka.std(ddof=0))) for k, g in df.groupby("solvent")}
    y = np.array([(v - scale[k][0]) / scale[k][1] for v, k in zip(df.pka.values, df.solvent)])
    members = []
    for s in range(args.seeds):
        val = np.random.default_rng(100 + s).random(len(df)) < 0.1
        fit_idx, val_idx = np.where(~val)[0], np.where(val)[0]
        model, mu, sd = train_one([graphs[i] for i in fit_idx], y[fit_idx], [graphs[i] for i in val_idx], y[val_idx], s,
                                  args.epochs, n_solvents=len(SOLVENTS))
        members.append(dict(state=model.state_dict(), mu=float(mu), sd=float(sd)))
        print(f"seed {s} done", flush=True)
    Path(args.out).parent.mkdir(exist_ok=True)
    counts = {"water": aq.site_class.value_counts().to_dict(), "dmso": dm.site_class.value_counts().to_dict()}
    torch.save(dict(members=members, solvents=SOLVENTS, class_counts=counts, solvent_scale=scale,
                    n_train={"water": len(aq), "dmso": len(dm)}), args.out)
    print(f"saved {len(members)} members trained on {len(aq)} aqueous + {len(dm)} DMSO sites")


if __name__ == "__main__":
    main()
