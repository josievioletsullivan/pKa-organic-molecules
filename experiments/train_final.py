"""Train the random forest used by the app on all aqueous data (train + both external sets).

Usage: python -m experiments.train_final
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from pka.data import load

OUT = Path(__file__).resolve().parent.parent / "models"


def main():
    parts = [load(k) for k in ("train", "novartis", "literature")]
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.vstack([p[1] for p in parts])
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.3, n_jobs=-1, random_state=0)
    model.fit(X, df.pka.values)
    OUT.mkdir(exist_ok=True)
    joblib.dump(
        dict(model=model, class_counts=df.site_class.value_counts().to_dict(), pka_range=(df.pka.min(), df.pka.max())),
        OUT / "rf_aqueous.joblib",
        compress=3,
    )
    print(f"trained on {len(df)} sites -> {OUT / 'rf_aqueous.joblib'}")


if __name__ == "__main__":
    main()
