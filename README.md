# Per-hydrogen pKa predictor (Chemistry 121 project)

Predict the pKa of a selected H on a drawn molecule. Plan: https://claude.ai/artifact/KVHVnsvAkdUbH2Qro3dWtV

## v0: aqueous baselines
- Data: Baltruschat & Czodrowski (CC BY 4.0), `data/raw/`. 5,969 training sites after cleaning; Novartis (280) and literature (119) external tests.
- Convention: each example is the protonated form of the site; the label is the pKa for removing one H from the site atom. Basic entries (amines, pyridines) are labelled with the pKa of their conjugate acid's N-H.
- Features (`pka/featurize.py`): 23 site descriptors + 2,048-bit atom-centred Morgan count fingerprint (radius 3).
- Run: `python -m venv venv && venv/bin/pip install -r requirements.txt && venv/bin/python -m experiments.baselines`
- Output: `results/baselines.csv`, `results/per_class.csv`.

## v1: GNN and draw-and-predict app
- GNN experiments: `venv/bin/python -m experiments.gnn --seeds 3` (about 3 min per seed per split on 4 CPUs; writes `results/gnn.csv`)
- App GNN ensemble: `venv/bin/python -m experiments.train_final_gnn --seeds 5` (about 17 min; writes `models/gnn_aqueous.pt`). The app uses it when present, else the random forest.
- Train the app model: `venv/bin/python -m experiments.train_final` (about 20 s; writes `models/rf_aqueous.joblib`)
- Run: `venv/bin/streamlit run app.py`, then open http://localhost:8501
- Draw in Ketcher and press Apply. Every acidic H and every basic site (as the N-H of its conjugate acid) is listed; pick one to highlight it.
- (v1) C-H, alcohol O-H, amine N-H, simple amide N-H and pyrrole N-H fell outside the aqueous training data and showed textbook values. v2 replaces those with DMSO predictions.

## v2: DMSO data and solvent as a feature
- Data: IUPAC compilation of pKa values in dipolar aprotic solvents (Leito et al., Pure Appl. Chem. 2025, 97, 973; Zenodo doi:10.5281/zenodo.12608876; CC BY-NC 4.0, reproduced by permission of IUPAC), in `data/raw/iupac_dmso/`. The licence is non-commercial: fine for a course project; do not ship the model commercially.
- Loader `pka/dmso.py`: uses the atom-mapped SMILES and acid-centre index, drops doubtful/unreliable values, merges repeats, adds keto copies of enol entries. 2,995 DMSO sites.
- Model: the same GNN with a solvent embedding (`SiteGNN(n_solvents=2)`), labels standardized per solvent.
- Experiments: `venv/bin/python -m experiments.multisolvent --seeds 3` (DMSO-only vs joint; about 20 min) and `--models gnn_joint_norm --tag _norm` (per-solvent scaling; about 16 min). Writes `results/multisolvent*.csv` and `results/dmso_test_predictions*.csv`.
- App model: `venv/bin/python -m experiments.train_final_multisolvent --seeds 5` (about 35 min; writes `models/gnn_multisolvent.pt`). The app uses it when present.
- Results (scaffold splits): DMSO MAE 1.74 (C-H 2.23, N-H 1.27, O-H 1.52) vs 11.9 for the textbook table; water MAE 0.708 (v1: 0.71).
- Don't run two trainings at once on 4 CPUs: each slows about 3x.
