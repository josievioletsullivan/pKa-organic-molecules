"""Site-centred featurization for per-hydrogen pKa prediction.

Convention: every example is the *protonated* form of a site. The label is the pKa
for removing one H from the site atom. Acidic entries (e.g. COOH) already carry
that H; basic entries (e.g. an amine) are protonated at the site, so the label is
the conjugate acid's pKa (pKaH), which is the pKa of that N-H.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

FP_SIZE = 2048
FP_RADIUS = 3
_ELEMENTS = ["C", "N", "O", "S", "P", "Se", "other"]
_HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]

# Functional-group classes for the lookup baseline, checked in order (first match wins).
# Each SMARTS has the site atom as its first atom, written in the protonated form.
SITE_CLASSES = [
    # cationic (basic-site) classes first so they are not caught by neutral N-H patterns
    ("guanidinium / amidinium", "[NX3+,NX4+,nH+;H1,H2,H3]=,:[CX3]"),
    ("pyridinium-like", "[nH+]"),
    ("anilinium", "[NX4+;H1,H2,H3]c"),
    ("alkyl ammonium", "[NX4+;H1,H2,H3]"),
    ("iminium", "[NX3+;H1,H2]=,:*"),
    ("sulfonic/phosphonic acid", "[OX2H1][S,P](=O)"),
    ("carboxylic acid", "[OX2H1]C(=O)"),
    ("tetrazole NH", "[nH]1nnnc1"),
    ("acyl sulfonamide / imide NH", "[NX3H1](C=O)[C,S]=O"),
    ("sulfonamide NH", "[NX3H1,NX3H2]S(=O)=O"),
    ("phenol", "[OX2H1]c"),
    ("enol / hydroxamic OH", "[OX2H1][C,N]=,:[C,O,N]"),
    ("alcohol", "[OX2H1][CX4]"),
    ("thiol", "[SX2H1]"),
    ("amide / aromatic NH", "[NX3H1+0,NX3H2+0,nH+0]"),
    ("C-H acid", "[CX4H1,CX4H2,CX4H3,CX3H1,CX2H1]"),
]
_CLASS_PATTERNS = [(name, Chem.MolFromSmarts(s)) for name, s in SITE_CLASSES]

_uncharger = rdMolStandardize.Uncharger()
_mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_SIZE)


def protonated_form(mol: Chem.Mol, site: int, site_type: str) -> Chem.Mol | None:
    """Neutralize the molecule, then put an extra H on the site for basic entries.

    Atom indices are preserved. Returns None if the site cannot carry the H.
    """
    m = Chem.RWMol(Chem.RemoveHs(mol))
    m = Chem.RWMol(_uncharger.uncharge(m))
    a = m.GetAtomWithIdx(site)
    if site_type == "basic":
        a.SetFormalCharge(a.GetFormalCharge() + 1)
        a.SetNumExplicitHs(a.GetTotalNumHs() + 1)
        a.SetNoImplicit(True)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    if m.GetAtomWithIdx(site).GetTotalNumHs() == 0:
        return None
    return m.GetMol()


def site_class(mol: Chem.Mol, site: int) -> str:
    for name, patt in _CLASS_PATTERNS:
        for match in mol.GetSubstructMatches(patt, uniquify=False):
            if match[0] == site:
                return name
    return "other"


def _onehot(value, choices):
    v = [0.0] * (len(choices) + 1)
    v[choices.index(value) if value in choices else len(choices)] = 1.0
    return v


def site_descriptors(mol: Chem.Mol, site: int) -> list[float]:
    """Hand-built descriptors that map onto Orgo II concepts."""
    AllChem.ComputeGasteigerCharges(mol)
    a = mol.GetAtomWithIdx(site)
    sym = a.GetSymbol() if a.GetSymbol() in _ELEMENTS else "other"
    gc = a.GetDoubleProp("_GasteigerCharge")
    gc = 0.0 if not np.isfinite(gc) else gc
    nbrs = a.GetNeighbors()
    nbr_gc = [n.GetDoubleProp("_GasteigerCharge") for n in nbrs]
    nbr_gc = [x for x in nbr_gc if np.isfinite(x)] or [0.0]
    dm = Chem.GetDistanceMatrix(mol)[site]
    ewg = Chem.MolFromSmarts("[$([CX3]=O),$([NX3+](=O)[O-]),$(C#N),$([SX4](=O)=O),$(C(F)(F)F)]")
    ewg_d = [dm[m[0]] for m in mol.GetSubstructMatches(ewg)] or [99]
    halo_d = [dm[x.GetIdx()] for x in mol.GetAtoms() if x.GetSymbol() in ("F", "Cl", "Br", "I")] or [99]
    feats = (
        _onehot(sym, _ELEMENTS)
        + _onehot(a.GetHybridization(), _HYB)
        + [
            float(a.GetFormalCharge()),
            float(a.GetIsAromatic()),
            float(a.IsInRing()),
            float(a.GetTotalNumHs()),
            float(a.GetDegree()),
            gc,
            float(np.mean(nbr_gc)),
            float(any(n.GetIsAromatic() for n in nbrs)),
            float(min(ewg_d)),
            float(sum(1 for d in ewg_d if d <= 3)),
            float(min(halo_d)),
            float(sum(1 for d in halo_d if d <= 3)),
            float(mol.GetNumHeavyAtoms()),
        ]
    )
    return feats


def site_fingerprint(mol: Chem.Mol, site: int) -> np.ndarray:
    fp = _mfpgen.GetCountFingerprintAsNumPy(mol, fromAtoms=[site])
    return np.log1p(fp.astype(np.float32))


def featurize(mol: Chem.Mol, site: int) -> np.ndarray:
    return np.concatenate([np.asarray(site_descriptors(mol, site), dtype=np.float32), site_fingerprint(mol, site)])
