"""Predict pKa for every ionizable hydrogen of a molecule.

Two kinds of site are reported:
- acidic H: an H already on the drawn molecule (O-H, N-H, S-H, C-H). The pKa is for removing it.
- basic site: a lone pair that can take an H+ (amines, pyridine-type N, amidines). The pKa is for
  the N-H of the conjugate acid (pKaH), i.e. the H that would sit there after protonation.

The drawn molecule is neutralized first, so a drawn ammonium or carboxylate maps onto the same
sites as its neutral form.

v2: with models/gnn_multisolvent.pt (water + DMSO, solvent as input) every site gets a water and a
DMSO prediction. The value shown is the water one for site types the aqueous data covers, and the
DMSO one for C-H, alcohol, amine N-H, amide and pyrrole N-H sites, which only the DMSO data covers.
The textbook table is kept as a reference column, not as the answer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from .featurize import featurize, protonated_form, site_class

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "rf_aqueous.joblib"
GNN_PATH = Path(__file__).resolve().parent.parent / "models" / "gnn_aqueous.pt"
MULTI_PATH = Path(__file__).resolve().parent.parent / "models" / "gnn_multisolvent.pt"
DMSO_HIGH = 35.0  # few DMSO measurements above this (23 of 2,995)
# Site types with almost no neutral examples in the DMSO data, whatever their broader class count says.
DMSO_SPARSE = {
    "amine N-H": "Only 2 neutral amine N-H acids in the DMSO data (ammonia 40.7, pyrrolidine 44.0): low confidence",
}

_BASIC_N = Chem.MolFromSmarts(
    "[$([NX3;H0,H1,H2;+0;!$(N-[C,S,P]=[O,S]);!$(N-a);!$(N-N=O);!$(N#*);!$(N=*)]),"  # alkyl amine
    "$([NX3;H0,H1,H2;+0;!$(N-[C,S,P]=[O,S]);$(N-a)]),"  # aniline
    "$([nX2;+0]),"  # pyridine-type
    "$([NX2;+0]=[CX3]-[NX3])]"  # amidine / guanidine imine N
)
_uncharger = rdMolStandardize.Uncharger()

# Textbook reference values (approximate, mixed water/DMSO, Orgo II tables) for site types the
# aqueous model has too little data on. First matching pattern wins; site atom is the first atom.
TEXTBOOK = [
    ("C-H between two carbonyls", "[CX4;!H0]([CX3]=O)[CX3]=O", 9.0, "9-13"),
    ("C-H alpha to nitro", "[CX4;!H0][NX3+](=O)[O-]", 10.0, "about 10"),
    ("C-H of cyclopentadiene", "[CX4;!H0;R1]1C=CC=C1", 16.0, "about 16"),
    ("C-H alpha to aldehyde/ketone", "[CX4;!H0][CX3](=O)[#6,#1]", 19.5, "19-20"),
    ("C-H alpha to ester/amide/acid", "[CX4;!H0][CX3](=O)[O,N]", 25.0, "about 25"),
    ("C-H alpha to nitrile", "[CX4;!H0]C#N", 25.0, "about 25"),
    ("terminal alkyne C-H", "[CX2H1]#C", 25.0, "about 25"),
    ("benzylic C-H", "[CX4;!H0]c", 41.0, "about 41"),
    ("allylic C-H", "[CX4;!H0]C=C", 43.0, "about 43"),
    ("aromatic C-H", "[cH]", 43.0, "about 43"),
    ("vinyl C-H", "[CX3H1,CX3H2]=C", 44.0, "about 44"),
    ("alkane C-H", "[CX4;!H0]", 50.0, "about 50"),
    ("amide N-H", "[NX3;H1,H2;+0]([CX3](=O)[#6,#1])[#6,#1;!$(C=O);!$(S=O)]", 17.0, "15-17"),
    ("primary amide N-H", "[NX3H2;+0][CX3](=O)[#6,#1]", 17.0, "15-17"),
    ("pyrrole/indole N-H", "[nH;+0;r5]1cccc1", 17.0, "16.5-17.5"),
    ("alcohol O-H", "[OX2H1][CX4]", 16.0, "15.5-18"),
    ("amine N-H", "[NX3;H1,H2,H3;+0;!$(N-[C,S,P]=[O,S,N]);!$(N-a);!$(N-[N,O])]", 36.0, "35-40"),
    ("aniline N-H", "[NX3;H1,H2;+0;!$(N-[C,S,P]=[O,S,N]);!$(N-[N,O]);$(N-c)]", 30.6, "about 31 (DMSO)"),
]
_TEXTBOOK = [(n, Chem.MolFromSmarts(sm), v, r) for n, sm, v, r in TEXTBOOK]


def textbook_value(mol: Chem.Mol, site: int):
    for name, patt, val, rng in _TEXTBOOK:
        if any(m[0] == site for m in mol.GetSubstructMatches(patt, uniquify=False)):
            return name, val, rng
    return None


@dataclass
class SitePrediction:
    atom: int
    element: str
    kind: str  # "acidic H" or "basic site (pKaH)"
    site_class: str
    pka: float  # value shown: ML prediction, or textbook value when source == "textbook"
    std: float
    n_train_class: int
    warning: str
    source: str = "model"  # "model" (water), "model (DMSO)" or "textbook"
    ml_pka: float = float("nan")
    textbook_range: str = ""
    solvent: str = "water"  # solvent of the value shown in `pka`
    pka_water: float = float("nan")
    std_water: float = float("nan")
    pka_dmso: float = float("nan")
    std_dmso: float = float("nan")
    textbook_name: str = ""

    @property
    def label(self) -> str:
        what = f"{self.element}-H" if self.kind == "acidic H" else f"{self.element}-H+ (conjugate acid)"
        return f"{what} on atom {self.atom + 1}"


class Predictor:
    """Model choice, best first: water + DMSO GNN ensemble (models/gnn_multisolvent.pt), aqueous GNN
    ensemble (models/gnn_aqueous.pt), random forest.

    The random forest bundle is always loaded for its training-set class counts.
    """

    def __init__(self, path: Path = MODEL_PATH, gnn_path: Path = GNN_PATH, use_gnn: bool = True,
                 multi_path: Path = MULTI_PATH):
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.class_counts: dict[str, int] = bundle["class_counts"]
        self.train_range = bundle["pka_range"]
        self.gnn = None
        self.multi = None
        self.dmso_counts: dict[str, int] = {}
        if use_gnn and multi_path.exists():
            import torch

            from .gnn import SiteGNN

            ck = torch.load(multi_path, map_location="cpu")
            self.multi = []
            for m in ck["members"]:
                net = SiteGNN(n_solvents=len(ck["solvents"]))
                net.load_state_dict(m["state"])
                net.eval()
                self.multi.append((net, m["mu"], m["sd"]))
            self.class_counts = ck["class_counts"]["water"]
            self.dmso_counts = ck["class_counts"]["dmso"]
            self.n_train = ck["n_train"]
            self.solvent_scale = ck.get("solvent_scale", {})  # per-solvent label (mean, sd)
        elif use_gnn and gnn_path.exists():
            import torch

            from .gnn import SiteGNN

            ck = torch.load(gnn_path, map_location="cpu")
            self.gnn = []
            for m in ck["members"]:
                net = SiteGNN()
                net.load_state_dict(m["state"])
                net.eval()
                self.gnn.append((net, m["mu"], m["sd"]))
        if self.multi:
            self.model_name = f"water + DMSO GNN ensemble of {len(self.multi)}"
        else:
            self.model_name = f"GNN ensemble of {len(self.gnn)}" if self.gnn else "random forest"

    def _predict_multi(self, mol: Chem.Mol, site: int) -> dict[str, tuple[float, float]]:
        import torch

        from .gnn import collate, mol_to_graph

        out = {}
        for solvent in ("water", "dmso"):
            batch = collate([mol_to_graph(mol, site, solvent)])
            m_s, s_s = self.solvent_scale.get(solvent, (0.0, 1.0))
            with torch.no_grad():
                preds = np.array([(float(net(*batch)[0]) * sd + mu) * s_s + m_s for net, mu, sd in self.multi])
            out[solvent] = (float(preds.mean()), float(preds.std()))
        return out

    def _predict_one(self, mol: Chem.Mol, site: int) -> tuple[float, float]:
        if self.multi:
            return self._predict_multi(mol, site)["water"]
        if self.gnn:
            import torch

            from .gnn import collate, mol_to_graph

            batch = collate([mol_to_graph(mol, site)])
            with torch.no_grad():
                preds = np.array([float(net(*batch)[0]) * sd + mu for net, mu, sd in self.gnn])
            return float(preds.mean()), float(preds.std())
        x = featurize(mol, site)[None, :]
        per_tree = np.array([t.predict(x)[0] for t in self.model.estimators_])
        return float(per_tree.mean()), float(per_tree.std())

    def sites(self, mol: Chem.Mol) -> list[SitePrediction]:
        mol = _uncharger.uncharge(Chem.RemoveHs(mol))
        Chem.SanitizeMol(mol)
        basic = {m[0] for m in mol.GetSubstructMatches(_BASIC_N)}
        out: list[SitePrediction] = []
        for a in mol.GetAtoms():
            i = a.GetIdx()
            if a.GetTotalNumHs() > 0 and a.GetSymbol() in ("O", "N", "S", "C"):
                pm = protonated_form(mol, i, "acidic")
                if pm is not None:
                    out.append(self._make(pm, i, "acidic H"))
            if i in basic:
                pm = protonated_form(mol, i, "basic")
                if pm is not None:
                    out.append(self._make(pm, i, "basic site (pKaH)"))
        return sorted(out, key=lambda s: s.pka)

    def _make(self, pm: Chem.Mol, i: int, kind: str) -> SitePrediction:
        if self.multi:
            return self._make_multi(pm, i, kind)
        cls = site_class(pm, i)
        pka, std = self._predict_one(pm, i)
        n = self.class_counts.get(cls, 0)
        el = pm.GetAtomWithIdx(i).GetSymbol()
        warning = ""
        tb = textbook_value(pm, i) if kind == "acidic H" else None
        if tb is not None:
            name, val, rng = tb
            return SitePrediction(
                i, el, kind, name, val, float("nan"), n,
                "Outside the aqueous training data: textbook value shown, not an ML prediction",
                source="textbook", ml_pka=pka, textbook_range=rng,
            )
        if kind == "acidic H" and el == "C":
            warning = "C-H acid with no textbook match: low confidence"
        elif n < 30:
            warning = f"Few training examples for this site type ({n})"
        return SitePrediction(i, el, kind, cls, pka, std, n, warning, ml_pka=pka)

    def _make_multi(self, pm: Chem.Mol, i: int, kind: str) -> SitePrediction:
        cls = site_class(pm, i)
        el = pm.GetAtomWithIdx(i).GetSymbol()
        p = self._predict_multi(pm, i)
        (pw, sw), (pd_, sd_) = p["water"], p["dmso"]
        tb = textbook_value(pm, i) if kind == "acidic H" else None
        tb_name, tb_rng = (tb[0], tb[2]) if tb else ("", "")
        n_w, n_d = self.class_counts.get(cls, 0), self.dmso_counts.get(cls, 0)
        common = dict(pka_water=pw, std_water=sw, pka_dmso=pd_, std_dmso=sd_, textbook_range=tb_rng, textbook_name=tb_name)
        # Show DMSO for site types the aqueous data does not cover (the old textbook fallbacks and any C-H).
        use_dmso = kind == "acidic H" and (tb is not None or el == "C")
        label = tb_name or cls
        if use_dmso:
            warning = DMSO_SPARSE.get(tb_name, "")
            if warning:
                pass
            elif pd_ > DMSO_HIGH:
                warning = f"Above pKa {DMSO_HIGH:.0f} in DMSO there are only 23 training measurements: extrapolation, low confidence"
            elif n_d < 30:
                warning = f"Few DMSO training examples for this site type ({n_d})"
            return SitePrediction(i, el, kind, label, pd_, sd_, n_d, warning, source="model (DMSO)", ml_pka=pd_,
                                  solvent="DMSO", **common)
        warning = f"Few training examples for this site type ({n_w})" if n_w < 30 else ""
        return SitePrediction(i, el, kind, label, pw, sw, n_w, warning, ml_pka=pw, solvent="water", **common)
