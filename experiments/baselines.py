"""Tier 0-2 baselines on aqueous per-site pKa.

Usage: python -m experiments.baselines   (from the repo root)
Writes results/baselines.csv and results/per_class.csv.
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pka.data import load

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
SEED = 0


class ClassLookup:
    """Tier 0: predict the training median pKa of the site's functional-group class."""

    def fit(self, df):
        self.table = df.groupby("site_class").pka.median().to_dict()
        self.default = df.pka.median()
        return self

    def predict(self, df):
        return np.array([self.table.get(c, self.default) for c in df.site_class])


def models():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))),
        "random_forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.3, n_jobs=-1, random_state=SEED),
        "lightgbm": lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.3, min_child_samples=10, verbose=-1, random_state=SEED),
    }


def metrics(y, p):
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return dict(n=len(y), mae=np.abs(e).mean(), rmse=np.sqrt((e**2).mean()), r2=1 - (e**2).sum() / ss, within1=(np.abs(e) <= 1).mean())


def run():
    tr_df, tr_X = load("train")
    tests = {k: load(k) for k in ("novartis", "literature")}
    print(f"train sites: {len(tr_df)}; " + ", ".join(f"{k}: {len(v[0])}" for k, v in tests.items()))

    splits = {
        "random": ShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED),
        "scaffold": GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED),
    }
    rows, per_class = [], []
    for split_name, splitter in splits.items():
        tr_idx, te_idx = next(splitter.split(tr_X, groups=tr_df.scaffold.values))
        a, b = tr_df.iloc[tr_idx], tr_df.iloc[te_idx]
        rows.append(dict(eval=split_name, model="chemaxon_marvin (reference)", **metrics(b.pka.values, b.marvin_pka.values)))
        lk = ClassLookup().fit(a)
        rows.append(dict(eval=split_name, model="class_lookup", **metrics(b.pka.values, lk.predict(b))))
        for name, m in models().items():
            m.fit(tr_X[tr_idx], a.pka.values)
            p = m.predict(tr_X[te_idx])
            rows.append(dict(eval=split_name, model=name, **metrics(b.pka.values, p)))
            if split_name == "scaffold" and name == "lightgbm":
                bb = b.assign(err=np.abs(p - b.pka.values), lookup_err=np.abs(lk.predict(b) - b.pka.values))
                per_class = bb.groupby("site_class").agg(n=("err", "size"), lgbm_mae=("err", "mean"), lookup_mae=("lookup_err", "mean")).sort_values("n", ascending=False)
        print(pd.DataFrame([r for r in rows if r["eval"] == split_name]).round(3).to_string(index=False))

    # External test sets: train on everything.
    lk = ClassLookup().fit(tr_df)
    fitted = {name: m.fit(tr_X, tr_df.pka.values) for name, m in models().items()}
    for tname, (df, X) in tests.items():
        rows.append(dict(eval=tname, model="chemaxon_marvin (reference)", **metrics(df.pka.values, df.marvin_pka.values)))
        rows.append(dict(eval=tname, model="class_lookup", **metrics(df.pka.values, lk.predict(df))))
        for name, m in fitted.items():
            rows.append(dict(eval=tname, model=name, **metrics(df.pka.values, m.predict(X))))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "baselines.csv", index=False)
    per_class.to_csv(OUT / "per_class.csv")
    print(res.round(3).to_string(index=False))
    print(per_class.round(2).to_string())
    print(tr_df.site_class.value_counts().to_string())


if __name__ == "__main__":
    run()
