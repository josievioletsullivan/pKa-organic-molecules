"""Take your pick of pKa: draw a molecule, click a hydrogen, get its pKa in water and DMSO.

Run: streamlit run app.py
"""
from __future__ import annotations


import pandas as pd
import streamlit as st
from rdkit import Chem
from streamlit_ketcher import st_ketcher

from pka import view3d
from pka.predict import Predictor

st.set_page_config(page_title="Take your pick of pKa", layout="wide")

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


@st.cache_data(show_spinner=False, max_entries=64)
def scene(smiles: str) -> tuple[list, dict | None]:
    sites = predictor().sites(Chem.MolFromSmiles(smiles))
    return sites, view3d.build(smiles, sites)


viewer3d = st.components.v2.component("pka_viewer3d", js=view3d.JS, css=view3d.CSS)


def fmt(pka: float, std: float | None = None) -> str:
    """Big value with a small, quiet ± part."""
    if pka != pka:  # NaN
        return "n/a"
    if std is None or std != std:
        return f"{pka:.1f}"
    return f'{pka:.1f}<span class="pm">± {std:.1f}</span>'


def number(col, label: str, value: str, note: str = "") -> None:
    col.markdown(f'<div class="lbl">{label}</div><div class="num">{value}</div>'
                 + (f'<div class="note">{note}</div>' if note else ""), unsafe_allow_html=True)


st.markdown(
    """
    <style>
    header[data-testid="stHeader"] {background: transparent; height: 0;}
    .block-container {padding-top: 4.5rem; padding-bottom: 6rem; max-width: 1320px;}
    h1 {font-weight: 300 !important; font-size: 3.1rem !important; letter-spacing: -0.025em;
        padding-bottom: 0 !important; line-height: 1.1 !important;}
    .sub {font-weight: 300; font-style: italic; font-size: 1.1rem; letter-spacing: 0.02em;
          color: #000; margin: 0.6rem 0 3.6rem 0;}
    .lbl {font-size: 0.95rem; letter-spacing: 0.02em; color: #000;}
    .num {font-size: 4.2rem; font-weight: 300; line-height: 1.05; letter-spacing: -0.02em;
          font-variant-numeric: lining-nums tabular-nums; animation: rise .55s cubic-bezier(.2,.7,.2,1) both;}
    .num .pm {font-size: 1.1rem; color: #000; margin-left: 0.45rem; letter-spacing: 0; vertical-align: 0.35em;}
    .note {font-size: 0.85rem; font-style: italic; letter-spacing: 0.02em; color: #000; margin-top: 0.2rem;}
    .site {font-size: 1.05rem; font-style: italic; font-weight: 300; color: #000; margin: 0.4rem 0 1.4rem 0;
           animation: rise .45s cubic-bezier(.2,.7,.2,1) both;}
    .hint {font-size: 0.95rem; font-style: italic; letter-spacing: 0.02em; color: #000;
           text-align: center; margin-top: 0.2rem;}
    @keyframes rise {from {opacity: 0; transform: translateY(8px);} to {opacity: 1; transform: none;}}
    @keyframes pulse {0%, 100% {opacity: .45;} 50% {opacity: 1;}}
    /* Example picker: a single hairline instead of a box */
    [data-testid="stSelectbox"] [role="group"] {
        border: none !important; border-bottom: 1px solid #e3e3e3 !important; border-radius: 0 !important;
        background: transparent !important; box-shadow: none !important; transition: border-color .25s ease;}
    [data-testid="stSelectbox"] [role="group"]:hover {border-bottom-color: #000 !important;}
    [data-testid="stSelectbox"] input {padding-left: 0 !important; letter-spacing: 0.02em;}
    /* Sketcher as a floating sheet */
    iframe[title*="ketcher"] {box-shadow: 0 1px 2px rgba(0,0,0,.04), 0 12px 40px rgba(0,0,0,.07);}
    /* Expanders: hairline, no box */
    [data-testid="stExpander"] details {border: none; border-top: 1px solid #efefef; border-radius: 0;}
    [data-testid="stExpander"] summary {padding-left: 0; letter-spacing: 0.02em;
        font-size: 0.92rem; color: #000; background: transparent !important;}
    [data-testid="stExpander"] summary:hover {color: #000;}
    [data-testid="stExpander"] summary svg {display: none;}
    hr {border-color: #efefef;}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {color: #000 !important;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Take your pick of pKa")
st.markdown('<div class="sub">Draw any molecule, highlight any hydrogen</div>', unsafe_allow_html=True)

P = predictor()
left, right = st.columns([1, 1.05], gap="large")
with left:
    ex = st.selectbox("Example", list(EXAMPLES), index=0, label_visibility="collapsed")
    smiles = st_ketcher(EXAMPLES[ex], height=460, key=f"ketcher-{ex}")

mol = Chem.MolFromSmiles(smiles) if smiles else None
if mol is None:
    right.markdown('<div class="hint">Draw a molecule, then press Apply.</div>', unsafe_allow_html=True)
    st.stop()
if len(Chem.GetMolFrags(mol)) > 1:
    right.markdown('<div class="hint">Draw a single molecule (no salts or mixtures).</div>', unsafe_allow_html=True)
    st.stop()
smiles = Chem.MolToSmiles(mol)
sites, view = scene(smiles)
if not sites:
    right.markdown('<div class="hint">No hydrogens or basic sites found.</div>', unsafe_allow_html=True)
    st.stop()

# The chosen site lives in session state, keyed by the molecule, so a new drawing starts unselected.
state_key = f"pick-{smiles}"
chosen = sites[st.session_state[state_key]] if state_key in st.session_state else None

with right:
    if view is None:
        st.markdown('<div class="hint">Could not build a 3D structure for this molecule.</div>',
                    unsafe_allow_html=True)
        st.stop()
    result = viewer3d(
        data=dict(key=smiles, **{k: view[k] for k in ("molblock", "dots", "levels", "palette", "haze_density",
                                                       "haze_esp", "haze_iso", "vmax")},
                  targets={str(i): k for i, k in view["targets"].items()},
                  chosen=st.session_state.get(state_key),
                  label=None if chosen is None else f"{chosen.pka:.1f}  {'H₂O' if chosen.solvent == 'water' else 'DMSO'}"),
        key="viewer3d",
        on_picked_change=lambda: None,
        height=460,
    )
    if result.picked is not None and result.picked != st.session_state.get(state_key):
        st.session_state[state_key] = int(result.picked)
        st.rerun()

    if chosen is None:
        st.markdown('<div class="hint">Select a hydrogen</div>', unsafe_allow_html=True)
        st.stop()

    basic = chosen.kind.startswith("basic")
    st.markdown(f'<div class="site">{chosen.site_class}' + (" · conjugate acid" if basic else "") + "</div>",
                unsafe_allow_html=True)
    if P.multi:
        c1, c2 = st.columns(2)
        extrap = chosen.solvent == "DMSO"
        number(c1, "Water", fmt(chosen.pka_water, None if extrap else chosen.std_water),
               "extrapolated" if extrap else "")
        number(c2, "DMSO", fmt(chosen.pka_dmso, chosen.std_dmso))
    elif chosen.source == "textbook":
        number(st, "Textbook", chosen.textbook_range)
    else:
        number(st, "Water", fmt(chosen.pka, chosen.std))

    with st.expander("See why"):
        if chosen.site_class in WHY:
            st.markdown(WHY[chosen.site_class])
        if chosen.textbook_range:
            st.markdown(f"Textbook table ({chosen.textbook_name or chosen.site_class}): {chosen.textbook_range}")
        if chosen.warning:
            st.markdown(f"*{chosen.warning}*")
        if P.multi:
            st.markdown(SOLVENT_NOTE)
            if chosen.solvent == "DMSO":
                st.markdown("*The water value is extrapolated: the model has no aqueous training data for this "
                            "site type.*")
        st.caption("± is the spread across the ensemble's members, a rough uncertainty, not a calibrated interval. "
                   "Each dot is a sample of an approximate electron density, colored by electrostatic potential from force-field charges (red electron-rich, "
                   "blue electron-poor), not a quantum calculation.")

with st.expander("All sites"):
    st.dataframe(
        pd.DataFrame(
            dict(
                site=[s.label for s in sites],
                type=[s.site_class for s in sites],
                water=[round(s.pka_water if P.multi else s.pka, 1) for s in sites],
                DMSO=[round(s.pka_dmso, 1) if P.multi else None for s in sites],
                textbook=[s.textbook_range for s in sites],
                note=[s.warning for s in sites],
            )
        ),
        hide_index=True,
        width="stretch",
    )

with st.expander("About"):
    st.caption(f"Model: {P.model_name}. Trained on aqueous sites from Baltruschat & Czodrowski (CC BY 4.0) and DMSO "
               "sites from the IUPAC compilation, Leito et al. 2025 (CC BY-NC 4.0, reproduced by permission of IUPAC). "
               "3D viewer: 3Dmol.js (BSD). Font: Spectral (OFL).")
