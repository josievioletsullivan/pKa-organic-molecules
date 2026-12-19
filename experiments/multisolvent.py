"""v2: water + DMSO GNN with solvent as an input feature.

Usage: python -m experiments.multisolvent [--seeds 3] [--epochs 150]
Writes results/multisolvent.csv (overall and per X-H bond) and results/dmso_test_predictions.csv.

Splits
- Aqueous: the same scaffold split as experiments.gnn (Baltruschat training set, seed 0), so the
  aqueous number is comparable with v1's 0.71.
- DMSO: scaffold split (20 % test) on `group` (scaffold, or SMILES for acyclic molecules). A keto
  tautomer copy always sits in the same fold as its enol.
Models scored on the DMSO test set
- textbook: the Orgo II table the app showed before (only sites it matches).
- class median: median DMSO pKa of the site's functional-group class in the DMSO training fold.
- gnn_dmso_only: GNN trained on DMSO training sites alone.
- gnn_joint: one GNN trained on aqueous + DMSO training sites, solvent as input.
- gnn_joint_norm: as gnn_joint, but labels are standardized per solvent, (y - mu_s) / sd_s, so the
  wider DMSO range (sd about 7 vs 3 in water) does not dominate the squared-error loss.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

from experiments.baselines import SEED, metrics
from experiments.gnn import predict, train_one
from pka.data import load
from pka.dmso import load_dmso
from pka.gnn import SOLVENTS, mol_to_graph
from pka.predict import textbook_value

OUT = Path(__file__).resolve().parent.parent / "results"


def split(groups, seed=SEED, test=0.2, val=0.1):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed).split(groups, groups=groups))
    vmask = np.random.default_rng(seed).random(len(tr)) < val
    return tr[~vmask], tr[vmask], te


def scores(name, model, y, p, bonds):
    rows = [dict(eval=name, subset="all", model=model, **metrics(y, p))]
    for b in ("C-H", "N-H", "O-H"):
        m = bonds == b
        if m.sum() >= 5:
            rows.append(dict(eval=name, subset=b, model=model, **metrics(y[m], p[m])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--models", default="gnn_dmso_only,gnn_joint", help="comma list; also gnn_joint_norm")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()
    which = args.models.split(",")
    torch.set_num_threads(4)

    aq, _ = load("train")
    dm = load_dmso()
    print(f"aqueous {len(aq)} sites, DMSO {len(dm)} sites", flush=True)
    aq_g = [mol_to_graph(m, s, "water") for m, s in zip(aq.mol, aq.site)]
    dm_g = [mol_to_graph(m, s, "dmso") for m, s in zip(dm.mol, dm.site)]
    a_fit, a_val, a_te = split(aq.scaffold.values)
    d_fit, d_val, d_te = split(dm.group.values)
    ya, yd = aq.pka.values, dm.pka.values
    d_test = dm.iloc[d_te].reset_index(drop=True)
    yt, bonds = d_test.pka.values, d_test.bond.values
    print(f"DMSO fit/val/test: {len(d_fit)}/{len(d_val)}/{len(d_te)}", flush=True)
    overlap = set(d_test.smiles) & set(aq.smiles.iloc[np.r_[a_fit, a_val]])
    print(f"DMSO test molecules also in the aqueous training fold: {len(overlap)}", flush=True)

    rows = []
    # textbook baseline, on the sites the table covers
    tb = np.array([(textbook_value(m, s) or (None, np.nan))[1] for m, s in zip(d_test.mol, d_test.site)], dtype=float)
    cov = ~np.isnan(tb)
    rows += scores("dmso_test", f"textbook table (covers {cov.sum()}/{len(cov)})", yt[cov], tb[cov], bonds[cov])
    d_test["textbook"] = tb
    # class-median baseline
    dtrain = dm.iloc[np.r_[d_fit, d_val]]
    tab, by_el, default = dtrain.groupby("site_class").pka.median(), dtrain.groupby("element").pka.median(), dtrain.pka.median()
    cm = np.array([tab.get(c, by_el.get(e, default)) for c, e in zip(d_test.site_class, d_test.element)])
    rows += scores("dmso_test", "class median", yt, cm, bonds)
    d_test["class_median"] = cm

    pick = lambda gs, idx: [gs[i] for i in idx]  # noqa: E731
    preds = {k: [] for k in which}
    aq_preds = {k: [] for k in which if k != "gnn_dmso_only"}
    fit_g = pick(aq_g, a_fit) + pick(dm_g, d_fit)
    val_g = pick(aq_g, a_val) + pick(dm_g, d_val)
    # per-solvent standardization, fitted on the training folds
    ma, sa = ya[a_fit].mean(), ya[a_fit].std()
    md, sdd = yd[d_fit].mean(), yd[d_fit].std()
    for s in range(args.seeds):
        if "gnn_dmso_only" in which:
            t0 = time.time()
            m, mu, sd = train_one(pick(dm_g, d_fit), yd[d_fit], pick(dm_g, d_val), yd[d_val], s, args.epochs)
            preds["gnn_dmso_only"].append(predict(m, pick(dm_g, d_te), mu, sd))
            print(f"seed {s} dmso-only: MAE {np.abs(preds['gnn_dmso_only'][-1] - yt).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if "gnn_joint" in which:
            t0 = time.time()
            m, mu, sd = train_one(fit_g, np.r_[ya[a_fit], yd[d_fit]], val_g, np.r_[ya[a_val], yd[d_val]], s, args.epochs,
                                  n_solvents=len(SOLVENTS))
            preds["gnn_joint"].append(predict(m, pick(dm_g, d_te), mu, sd))
            aq_preds["gnn_joint"].append(predict(m, pick(aq_g, a_te), mu, sd))
            print(f"seed {s} joint: DMSO MAE {np.abs(preds['gnn_joint'][-1] - yt).mean():.3f}, "
                  f"aqueous MAE {np.abs(aq_preds['gnn_joint'][-1] - ya[a_te]).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if "gnn_joint_norm" in which:
            t0 = time.time()
            y_fit = np.r_[(ya[a_fit] - ma) / sa, (yd[d_fit] - md) / sdd]
            y_val = np.r_[(ya[a_val] - ma) / sa, (yd[d_val] - md) / sdd]
            m, mu, sd = train_one(fit_g, y_fit, val_g, y_val, s, args.epochs, n_solvents=len(SOLVENTS))
            preds["gnn_joint_norm"].append(predict(m, pick(dm_g, d_te), mu, sd) * sdd + md)
            aq_preds["gnn_joint_norm"].append(predict(m, pick(aq_g, a_te), mu, sd) * sa + ma)
            print(f"seed {s} joint_norm: DMSO MAE {np.abs(preds['gnn_joint_norm'][-1] - yt).mean():.3f}, "
                  f"aqueous MAE {np.abs(aq_preds['gnn_joint_norm'][-1] - ya[a_te]).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)

    for name, ps in preds.items():
        p = np.mean(ps, axis=0)
        rows += scores("dmso_test", f"{name} ensemble{args.seeds}", yt, p, bonds)
        rows += scores("dmso_test", f"{name} single (seed 0)", yt, ps[0], bonds)
        d_test[name] = p
        d_test[f"{name}_std"] = np.std(ps, axis=0)
    # textbook vs GNN on exactly the sites the table covers
    for name in which:
        rows += scores("dmso_test_textbook_sites", f"{name} ensemble{args.seeds}", yt[cov], d_test[name].values[cov], bonds[cov])
    for name, ps in aq_preds.items():
        rows += scores("aqueous_scaffold_test", f"{name} ensemble{args.seeds}", ya[a_te], np.mean(ps, axis=0),
                       aq.element.values[a_te] + "-H")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"multisolvent{args.tag}.csv", index=False)
    d_test.drop(columns=["mol"]).to_csv(OUT / f"dmso_test_predictions{args.tag}.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
