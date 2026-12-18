"""Draw a molecule, pick a hydrogen, get its pKa.

Run: streamlit run app.py
"""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.MolStandardize import rdMolStandardize
from streamlit_ketcher import st_ketcher

from pka.featurize import protonated_form
from pka.predict import Predictor, SitePrediction

st.set_page_config(page_title="pKa of any hydrogen", layout="wide")

# One-line Orgo II explanations for each site type, shown under the prediction.
WHY = {
    "carboxylic acid": "The carboxylate is resonance-stabilized: the negative charge is shared by two oxygens.",
    "phenol": "The phenoxide charge delocalizes into the ring; electron-withdrawing groups ortho/para lower the pKa.",
    "sulfonic/phosphonic acid": "Charge spread over three oxygens on a strongly electron-withdrawing S or P center.",
    "thiol": "S-H is weaker than O-H and S is larger, so the thiolate holds charge well: thiols beat alcohols.",
    "alkyl ammonium": "This is the pKa of the conjugate acid (R3N-H+). Alkyl groups donate electrons and stabilize the cation.",
    "anilinium": "The aniline lone pair is delocalized into the ring, so the anilinium N-H+ is much more acidic than an alkylammonium.",
    "pyridinium-like": "The lone pair sits in an sp2 orbital (more s character, held tighter), so pyridine is a weak base.",
    "guanidinium / amidinium": "The protonated form is resonance-stabilized over several nitrogens, so the conjugate acid is very weak (high pKa).",
    "iminium": "Conjugate acid of an imine; the sp2 nitrogen is a weaker base than an amine.",
    "acyl sulfonamide / imide NH": "Two flanking carbonyl or sulfonyl groups delocalize the N anion, like a 1,3-dicarbonyl.",
    "sulfonamide NH": "The sulfonyl group withdraws electrons and delocalizes the N anion.",
    "amide / aromatic NH": "N anion stabilized by resonance into an attached carbonyl or aromatic ring.",
    "enol / hydroxamic OH": "The anion is conjugated with a neighboring C=C, C=O or C=N.",
    "tetrazole NH": "The anion is aromatic and spread over four nitrogens: about as acidic as a carboxylic acid.",
    "C-H between two carbonyls": "The enolate is delocalized onto two oxygens (1,3-dicarbonyl), the classic acidic C-H.",
    "C-H alpha to nitro": "The nitronate anion places charge on two oxygens.",
    "C-H of cyclopentadiene": "Deprotonation gives the aromatic cyclopentadienyl anion (6 pi electrons).",
    "C-H alpha to aldehyde/ketone": "Removing it gives a resonance-stabilized enolate.",
    "C-H alpha to ester/amide/acid": "The enolate is less stabilized because the O or N lone pair already donates into the C=O.",
    "C-H alpha to nitrile": "The anion is delocalized onto the nitrile nitrogen.",
    "terminal alkyne C-H": "sp carbon has 50% s character, so the acetylide lone pair is held close to the nucleus.",
    "benzylic C-H": "The benzyl anion is resonance-stabilized by the ring.",
    "allylic C-H": "The allyl anion is resonance-stabilized.",
    "aromatic C-H": "sp2 carbon, no resonance help: the aryl anion lone pair is orthogonal to the pi system.",
    "vinyl C-H": "sp2 carbon with no resonance stabilization.",
    "alkane C-H": "sp3 carbon, no stabilization at all: among the weakest acids.",
    "alcohol O-H": "The alkoxide charge sits on one oxygen with no resonance help.",
    "amine N-H": "N is less electronegative than O, so an amide anion (R2N-) is a very strong base.",
    "aniline N-H": "The anilide anion's lone pair delocalizes into the ring, so aniline N-H is far more acidic than an alkylamine N-H.",
    "amide N-H": "The N anion is delocalized into the carbonyl.",
    "primary amide N-H": "The N anion is delocalized into the carbonyl.",
    "pyrrole/indole N-H": "The N lone pair is part of the aromatic sextet; the anion stays aromatic.",
    "C-H acid": "Carbon acidity tracks how well the carbanion is stabilized: resonance, induction, s character, aromaticity.",
}

SOLVENT_NOTE = ("**Water vs DMSO:** DMSO cannot hydrogen-bond to an anion, so a small, localized anion (alkoxide, "
                "carboxylate) is far less stabilized than in water and its pKa is much higher (acetic acid 4.8 in water, "
                "12.3 in DMSO). A large, delocalized carbanion barely notices, so C-H acids shift much less. Orgo II "
                "tables for C-H, alcohol and amine acids are mostly DMSO-based values.")

EXAMPLES = {
    "Acetic acid": "CC(=O)O",
    "Acetone": "CC(C)=O",
    "Fluorene": "C1c2ccccc2-c2ccccc21",
    "Nitromethane": "C[N+](=O)[O-]",
    "Ethyl acetoacetate": "CCOC(=O)CC(C)=O",
    "Chloroacetic acid": "ClCC(=O)O",
    "p-Nitrophenol": "Oc1ccc(cc1)[N+](=O)[O-]",
    "Acetylacetone": "CC(=O)CC(C)=O",
    "Glycine": "NCC(=O)O",
    "Pyridine": "c1ccncc1",
    "Imidazole": "c1c[nH]cn1",
    "Propyne": "C#CC",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
}


@st.cache_resource
def predictor() -> Predictor:
    return Predictor()


def color_for(pka: float) -> tuple[float, float, float]:
    """Red (strong acid) to blue (weak acid), clipped to pKa 0-50 on a log-ish scale."""
    t = min(max(math.log1p(max(pka, 0)) / math.log1p(50), 0.0), 1.0)
    return (1.0 - 0.6 * t, 0.45 + 0.1 * t, 0.35 + 0.6 * t)


def draw(mol: Chem.Mol, sites: list[SitePrediction], chosen: SitePrediction | None) -> str:
    """Draw the molecule with atom numbers, colored acidic sites, and the chosen H explicit."""
    base = rdMolStandardize.Uncharger().uncharge(Chem.RemoveHs(mol))
    if chosen is not None:
        kind = "basic" if chosen.kind.startswith("basic") else "acidic"
        base = protonated_form(base, chosen.atom, kind)
    m = Chem.RWMol(base)
    for a in m.GetAtoms():
        a.SetProp("atomNote", str(a.GetIdx() + 1))
    hl_atoms, hl_bonds, radii = {}, {}, {}
    best = {}
    for s in sites:
        if s.atom not in best or s.pka < best[s.atom].pka:
            best[s.atom] = s
    for i, s in best.items():
        hl_atoms[i] = color_for(s.pka)
        radii[i] = 0.35
    if chosen is not None:
        m = Chem.RWMol(Chem.AddHs(m, onlyOnAtoms=(chosen.atom,)))
        h = max(n.GetIdx() for n in m.GetAtomWithIdx(chosen.atom).GetNeighbors() if n.GetAtomicNum() == 1)
        m.GetAtomWithIdx(h).SetProp("atomNote", f"pKa {chosen.pka:.1f}")
        hl_atoms[chosen.atom] = (1.0, 0.85, 0.1)
        hl_atoms[h] = (1.0, 0.85, 0.1)
        radii[h] = 0.4
        hl_bonds[m.GetBondBetweenAtoms(chosen.atom, h).GetIdx()] = (1.0, 0.85, 0.1)
    rdDepictor.Compute2DCoords(m)
    d = rdMolDraw2D.MolDraw2DSVG(480, 340)
    opts = d.drawOptions()
    opts.annotationFontScale = 0.7
    opts.addStereoAnnotation = False
    opts.fixedBondLength = 40
    d.DrawMolecule(m, highlightAtoms=list(hl_atoms), highlightAtomColors=hl_atoms, highlightAtomRadii=radii,
                   highlightBonds=list(hl_bonds), highlightBondColors=hl_bonds)
    d.FinishDrawing()
    return d.GetDrawingText()


st.title("pKa of any hydrogen")
P = predictor()
if P.multi:
    st.caption(f"Draw a molecule, pick a hydrogen, and get its pKa. Model: {P.model_name}, trained on "
               f"{P.n_train['water']:,} aqueous sites (Baltruschat & Czodrowski, CC BY 4.0) and {P.n_train['dmso']:,} DMSO "
               "sites (IUPAC compilation, Leito et al. 2025, CC BY-NC 4.0, reproduced by permission of IUPAC). "
               "O-H/N-H acids and bases are shown in water; C-H, alcohol, amine N-H, amide and pyrrole N-H in DMSO.")
else:
    st.caption(f"Draw a molecule, pick a hydrogen, and get its pKa. Model: {P.model_name}, trained on 6,368 aqueous "
               "sites (Baltruschat & Czodrowski, CC BY 4.0). Sites outside the training data show a textbook value instead.")

left, right = st.columns([1.1, 1])
with left:
    ex = st.selectbox("Start from an example", list(EXAMPLES), index=0)
    smiles = st_ketcher(EXAMPLES[ex], height=420, key=f"ketcher-{ex}")
    st.caption("Draw or edit above, then press Apply in the editor. SMILES: " + (smiles or "(empty)"))

mol = Chem.MolFromSmiles(smiles) if smiles else None
if mol is None:
    right.warning("Draw a molecule to begin.")
    st.stop()
if len(Chem.GetMolFrags(mol)) > 1:
    right.warning("Draw a single molecule (no salts or mixtures).")
    st.stop()

sites = predictor().sites(mol)
if not sites:
    right.info("No hydrogens or basic sites found.")
    st.stop()

with right:
    labels = [f"{s.label} — pKa {s.pka:.1f}" + (" (textbook)" if s.source == "textbook" else f" ({s.solvent})")
              for s in sites]
    pick = st.radio("Which hydrogen?", range(len(sites)), format_func=lambda i: labels[i], index=0)
    chosen = sites[pick]
    if chosen.source == "textbook":
        st.metric("Textbook pKa", chosen.textbook_range)
    elif P.multi:
        c1, c2 = st.columns(2)
        c1.metric(f"Predicted pKa in {chosen.solvent}", f"{chosen.pka:.1f} ± {chosen.std:.1f}")
        if chosen.solvent == "DMSO":
            c2.metric("Model in water (not trained on this site type)", f"{chosen.pka_water:.1f}")
        else:
            c2.metric("Model in DMSO", f"{chosen.pka_dmso:.1f} ± {chosen.std_dmso:.1f}")
        if chosen.textbook_range:
            st.caption(f"Textbook table ({chosen.textbook_name}): {chosen.textbook_range}. Textbook tables mix water "
                       "and DMSO values, so they can differ from the DMSO prediction by several units for O-H and N-H.")
    else:
        st.metric("Predicted pKa", f"{chosen.pka:.1f} ± {chosen.std:.1f}")
    st.markdown(f"**Site type:** {chosen.site_class} ({chosen.kind})")
    if chosen.site_class in WHY:
        st.markdown(f"**Why:** {WHY[chosen.site_class]}")
    if chosen.warning:
        st.warning(chosen.warning)
    if P.multi:
        st.markdown(SOLVENT_NOTE)
    st.caption("± is the spread across the ensemble's members (or the forest's trees), a rough uncertainty, "
               "not a calibrated interval.")

st.subheader("Structure")
st.caption("Numbers are atom indices. Colored atoms carry an acidic H: red is more acidic, blue less. Yellow is the chosen H.")
st.image(draw(mol, sites, chosen))

st.subheader("All sites, most acidic first")
if P.multi:
    table = pd.DataFrame(
        dict(
            site=[s.label for s in sites],
            type=[s.site_class for s in sites],
            pKa=[round(s.pka, 1) for s in sites],
            solvent=[s.solvent for s in sites],
            uncertainty=[round(s.std, 1) for s in sites],
            water=[round(s.pka_water, 1) for s in sites],
            DMSO=[round(s.pka_dmso, 1) for s in sites],
            textbook=[s.textbook_range for s in sites],
            note=[s.warning for s in sites],
        )
    )
    st.caption("pKa is the value for the solvent shown. The water and DMSO columns give both model outputs; a water value "
               "for a C-H site is outside the aqueous training data and should not be trusted.")
    st.dataframe(table, hide_index=True, width="stretch")
    st.stop()
st.dataframe(
    pd.DataFrame(
        dict(
            site=[s.label for s in sites],
            type=[s.site_class for s in sites],
            pKa=[round(s.pka, 1) for s in sites],
            uncertainty=[None if s.source == "textbook" else round(s.std, 1) for s in sites],
            source=[s.source for s in sites],
            note=[s.warning for s in sites],
        )
    ),
    hide_index=True,
    width="stretch",
)
