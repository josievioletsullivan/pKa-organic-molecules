"""Load the Baltruschat & Czodrowski aqueous pKa data (CC BY 4.0) into site-level tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from .featurize import featurize, protonated_form, site_class

RDLogger.DisableLog("rdApp.*")
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
FILES = {
    "train": "combined_training_datasets_unique.sdf",
    "novartis": "novartis_cleaned_mono_unique_notraindata.sdf",
    "literature": "AvLiLuMoVe_cleaned_mono_unique_notraindata.sdf",
}


def load(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    rows, X = [], []
    for mol in Chem.SDMolSupplier(str(RAW / FILES[name])):
        if mol is None:
            continue
        site = int(mol.GetProp("marvin_atom"))  # 0-based heavy-atom index
        stype = mol.GetProp("marvin_pKa_type")
        pm = protonated_form(mol, site, stype)
        if pm is None:
            continue
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=pm)
        except Exception:
            scaf = ""
        rows.append(
            dict(
                smiles=Chem.MolToSmiles(pm),
                mol=pm,  # protonated form; `site` indexes its atoms
                site=site,
                site_type=stype,
                site_class=site_class(pm, site),
                element=pm.GetAtomWithIdx(site).GetSymbol(),
                scaffold=scaf,
                pka=float(mol.GetProp("pKa")),
                marvin_pka=float(mol.GetProp("marvin_pKa")),
                solvent="water",
            )
        )
        X.append(featurize(pm, site))
    return pd.DataFrame(rows), np.vstack(X)
