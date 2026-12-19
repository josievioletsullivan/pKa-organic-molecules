"""Load DMSO pKa values from the IUPAC dipolar aprotic compilation (Leito et al., Pure Appl. Chem. 2025,
97, 973; Zenodo doi:10.5281/zenodo.12608876, CC BY-NC 4.0, reproduced by permission of IUPAC).

Each row of `pKa_Data_Table.xlsx` gives the acid in its protonated form, an atom-mapped SMILES and
`Acid_center_index`, the atom-map number of the atom that loses the H. That matches the site
convention in `featurize.py`, so no neutralization or extra protonation is applied.

Cleaning:
- DMSO values only; non-numeric entries ("strong", "<0") dropped.
- Values the compilers labelled "doubtful" or "unreliable" dropped.
- Rows without a resolvable acid centre ("NF", "ND") dropped; for "a + b" (equivalent centres) the
  first is used.
- Repeated measurements of one site: the compilers' "preferred" value when there is one, else the median.

Tautomers: 1,3-dicarbonyls and similar keto/enol mixtures are stored as the enol, with the enol O-H as
the site. A student draws the keto form and clicks the C-H, so for entries named as a tautomer mixture
the keto form is added as a second example, with the site on the carbon that carries the H and the
same label (both tautomers give the same anion; the reported value is for the equilibrium mixture).

`group` is the scaffold, or the molecule's own SMILES when it has no ring, so that acyclic molecules
are not lumped into one empty-scaffold group in a scaffold split.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from .featurize import site_class

RDLogger.DisableLog("rdApp.*")
XLSX = Path(__file__).resolve().parent.parent / "data" / "raw" / "iupac_dmso" / "pKa_Data_Table.xlsx"


def _site_mol(mapped: str, center) -> tuple[Chem.Mol, int] | None:
    c = str(center).split("+")[0].strip()
    if not c.isdigit():
        return None
    mol = Chem.MolFromSmiles(mapped)
    if mol is None:
        return None
    mol = Chem.RemoveHs(mol)
    site = next((a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == int(c)), None)
    if site is None:
        return None
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    if mol.GetAtomWithIdx(site).GetTotalNumHs() == 0:
        return None
    return mol, site


_ENOL = Chem.MolFromSmarts("[OX2H1][CX3]=[CX3]")


def keto_form(mol: Chem.Mol, site: int) -> tuple[Chem.Mol, int] | None:
    """Enol O-H site -> keto tautomer with the site on the alpha carbon. Heavy-atom indices are kept."""
    match = next((m for m in mol.GetSubstructMatches(_ENOL) if m[0] == site), None)
    if match is None:
        return None
    o, c1, c2 = match
    m = Chem.RWMol(Chem.AddHs(mol))
    h = next(n.GetIdx() for n in m.GetAtomWithIdx(o).GetNeighbors() if n.GetAtomicNum() == 1)
    m.RemoveBond(o, h)
    m.AddBond(c2, h, Chem.BondType.SINGLE)
    m.GetBondBetweenAtoms(o, c1).SetBondType(Chem.BondType.DOUBLE)
    m.GetBondBetweenAtoms(c1, c2).SetBondType(Chem.BondType.SINGLE)
    for i in (o, c1, c2):
        m.GetAtomWithIdx(i).SetIsAromatic(False)
    for b in (m.GetBondBetweenAtoms(o, c1), m.GetBondBetweenAtoms(c1, c2)):
        b.SetIsAromatic(False)
    try:
        Chem.SanitizeMol(m)
        out = Chem.RemoveHs(m.GetMol())
    except Exception:
        return None
    return out, c2


def _site_key(mol: Chem.Mol, site: int) -> str:
    m = Chem.Mol(mol)
    m.GetAtomWithIdx(site).SetAtomMapNum(1)
    return Chem.MolToSmiles(m)


def load_dmso(path: Path = XLSX) -> pd.DataFrame:
    d = pd.read_excel(path, "pKa Data")
    d = d[d.DMSO_pKa.notna()].copy()
    d["value"] = pd.to_numeric(d.DMSO_pKa, errors="coerce")
    com = d.DMSO_Comments.fillna("").str.lower()
    d["preferred"] = com.str.contains("preferred")
    d = d[d.value.notna() & ~com.str.contains("doubtful|unreliable")]
    recs = {}
    for r in d.itertuples():
        got = _site_mol(r._6, r.Acid_center_index)  # column 6 is "Atom-mapped_SMILES"
        if got is None:
            continue
        mol, site = got
        key = _site_key(mol, site)
        rec = recs.setdefault(key, dict(mol=mol, site=site, compound=r.Compound, main=str(r.Main), vals=[], pref=[]))
        (rec["pref"] if r.preferred else rec["vals"]).append(float(r.value))
    rows = []
    for key, rec in recs.items():
        mol, site = rec["mol"], rec["site"]
        pka = float(np.median(rec["pref"])) if rec["pref"] else float(np.median(rec["vals"]))
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaf = ""
        group = scaf or Chem.MolToSmiles(mol)
        variants = [(mol, site, False)]
        if " + " in rec["compound"]:
            keto = keto_form(mol, site)
            if keto is not None and _site_key(*keto) not in recs:
                variants.append((*keto, True))
        for mol, site, is_keto in variants:
            rows.append(_row(mol, site, key if not is_keto else _site_key(mol, site), rec, pka, scaf, group, is_keto))
    return pd.DataFrame(rows)


def _row(mol, site, key, rec, pka, scaf, group, is_keto):
    return dict(
        smiles=Chem.MolToSmiles(mol),
        site_key=key,
        mol=mol,
        site=site,
        site_type="acidic",
        site_class=site_class(mol, site),
        bond=f"{mol.GetAtomWithIdx(site).GetSymbol()}-H",
        element=mol.GetAtomWithIdx(site).GetSymbol(),
        scaffold=scaf,
        group=group,
        pka=pka,
        n_values=len(rec["pref"]) + len(rec["vals"]),
        compound=rec["compound"],
        keto_tautomer=is_keto,
        solvent="dmso",
    )


if __name__ == "__main__":
    df = load_dmso()
    print(len(df), "DMSO sites")
    print(df.element.value_counts().to_string())
    print(df.groupby("element").pka.describe().round(1).to_string())
    print((df.mol.map(lambda m: Chem.GetFormalCharge(m)) != 0).sum(), "charged acids")
