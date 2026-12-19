"""3D view for picking a hydrogen: ball-and-stick model inside a stippled electron cloud.

Dots are sampled from a smooth promolecular density (a Gaussian per atom); a faint isosurface of the
same density sits behind them. Both are colored by the (softened) Coulomb potential of MMFF94 partial charges (Gasteiger if MMFF fails), on the textbook ESP rainbow:
red is electron-rich, blue electron-poor. A force-field approximation, not a quantum calculation.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdPartialCharges
from rdkit.Chem.MolStandardize import rdMolStandardize

BOHR = 0.529177  # Angstrom per bohr
SPACING = 0.3  # grid spacing, Angstrom
MARGIN = 3.5  # grid margin around the atoms, Angstrom
DOTS_PER_ATOM = 800  # dots in the electron cloud, per atom (Hs included)
CORE_CAP = 0.6  # density above this counts as this, so dots do not pile onto the nuclei
CORE_CUT = 0.75  # no dots above this density: keeps the bonds and atoms clear
HAZE_SPACING = 0.4  # grid spacing of the faint cloud surface, Angstrom
HAZE_ISO = 0.2  # density isovalue of that surface (about the van der Waals radius)
SOFT = 1.6  # Coulomb softening length, Angstrom: colors follow regions, not single nuclei
N_COLORS = 24


def _charges(mh: Chem.Mol) -> np.ndarray:
    props = AllChem.MMFFGetMoleculeProperties(mh)
    if props is not None:
        return np.array([props.GetMMFFPartialCharge(i) for i in range(mh.GetNumAtoms())])
    rdPartialCharges.ComputeGasteigerCharges(mh)
    q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in mh.GetAtoms()])
    return np.nan_to_num(q)


def _roygb(t: np.ndarray) -> list[str]:
    """Textbook ESP rainbow: 0 -> red, 0.25 yellow, 0.5 green, 0.75 cyan, 1 -> blue."""
    stops = np.array([[255, 0, 0], [255, 220, 0], [0, 200, 70], [0, 200, 255], [20, 40, 255]], float)
    x = np.clip(t, 0, 1) * 4
    i = np.minimum(x.astype(int), 3)
    f = (x - i)[:, None]
    rgb = (stops[i] * (1 - f) + stops[i + 1] * f).astype(int)
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb]


def _grid(xyz: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = xyz.min(0) - MARGIN
    n = np.ceil((xyz.max(0) + MARGIN - lo) / spacing).astype(int) + 1
    axes = (lo[k] + spacing * np.arange(n[k]) for k in range(3))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    return grid, lo, n


def _density(mh: Chem.Mol, xyz: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pt = Chem.GetPeriodicTable()
    rho = np.zeros(len(pts), np.float32)
    for a, p in zip(mh.GetAtoms(), xyz.astype(np.float32)):
        s_ = 0.55 * pt.GetRvdw(a.GetAtomicNum())
        rho += np.exp(-((pts - p) ** 2).sum(1) / (2 * s_ * s_))
    return rho


def _potential(xyz: np.ndarray, q: np.ndarray, pts: np.ndarray) -> np.ndarray:
    v = np.zeros(len(pts), np.float32)
    for p, qi in zip(xyz.astype(np.float32), q.astype(np.float32)):
        v += qi / np.sqrt(((pts - p) ** 2).sum(1) + SOFT ** 2)
    return v


def _cube_text(mh: Chem.Mol, xyz: np.ndarray, lo: np.ndarray, n: np.ndarray, spacing: float,
               vals: np.ndarray) -> str:
    o = lo / BOHR
    lines = ["pka-predictor", "grid", f"{mh.GetNumAtoms():5d} {o[0]:12.6f} {o[1]:12.6f} {o[2]:12.6f}"]
    for k in range(3):
        ax = [0.0, 0.0, 0.0]
        ax[k] = spacing / BOHR
        lines.append(f"{n[k]:5d} {ax[0]:12.6f} {ax[1]:12.6f} {ax[2]:12.6f}")
    for a, p in zip(mh.GetAtoms(), xyz / BOHR):
        lines.append(f"{a.GetAtomicNum():5d} {0.0:12.6f} {p[0]:12.6f} {p[1]:12.6f} {p[2]:12.6f}")
    body = "\n".join(" ".join(f"{x:.3e}" for x in row) for row in vals.reshape(-1, n[2]))
    return "\n".join(lines) + "\n" + body + "\n"


def _cloud(mh: Chem.Mol, xyz: np.ndarray, q: np.ndarray) -> dict:
    """Stippled electron cloud plus a faint surface behind it.

    Dots are drawn with probability proportional to a smooth promolecular density (one Gaussian per
    atom, width set by its van der Waals radius), so they crowd near the atoms and thin out at the
    edge. Each dot, and the surface, is colored by the softened Coulomb potential of the partial
    charges (red electron-rich, blue electron-poor)."""
    rng = np.random.default_rng(0)
    grid, _, _ = _grid(xyz, SPACING)
    rho = _density(mh, xyz, grid)
    # Leave the cores mostly empty so the ball-and-stick model stays visible and clickable.
    w = np.where((rho > 0.08) & (rho < CORE_CUT), np.minimum(rho, CORE_CAP), 0.0).astype(np.float64)
    n_dots = int(DOTS_PER_ATOM * mh.GetNumAtoms())
    idx = rng.choice(len(grid), size=n_dots, p=w / w.sum())
    pts = grid[idx] + rng.uniform(-SPACING / 2, SPACING / 2, size=(n_dots, 3)).astype(np.float32)
    v = _potential(xyz, q, pts)
    vmax = float(np.percentile(np.abs(v), 92)) or 0.1
    level = np.clip(np.round((v + vmax) / (2 * vmax) * (N_COLORS - 1)), 0, N_COLORS - 1).astype(int)

    hgrid, lo, n = _grid(xyz, HAZE_SPACING)
    return dict(
        dots=[round(float(c), 2) for c in pts.ravel()],
        levels=level.tolist(),
        palette=_roygb(np.arange(N_COLORS) / (N_COLORS - 1)),
        haze_density=_cube_text(mh, xyz, lo, n, HAZE_SPACING, _density(mh, xyz, hgrid)),
        haze_esp=_cube_text(mh, xyz, lo, n, HAZE_SPACING, _potential(xyz, q, hgrid)),
        haze_iso=HAZE_ISO,
        vmax=vmax,
    )


def build(smiles: str, sites: list) -> dict | None:
    """Everything the 3D viewer needs for one molecule.

    `sites` are SitePrediction objects (atom indices refer to the heavy-atom molecule). Returns a
    molblock with explicit Hs, the cloud (dots, colors, faint surface), and `targets`: 3D atom index -> site index, for every
    H of an acidic site and every basic N.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    base = rdMolStandardize.Uncharger().uncharge(Chem.RemoveHs(mol))
    mh = Chem.AddHs(base)  # heavy-atom indices are kept, Hs are appended
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xC0FFEE
    if AllChem.EmbedMolecule(mh, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, params) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
    except Exception:
        pass
    # Principal axes: longest extent along x, molecular plane facing the viewer.
    xyz = mh.GetConformer().GetPositions()
    xyz = xyz - xyz.mean(0)
    vecs = np.linalg.eigh(np.cov(xyz.T))[1][:, ::-1]
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] *= -1
    xyz = xyz @ vecs
    conf = mh.GetConformer()
    for i, (x, y, z) in enumerate(xyz):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    cloud = _cloud(mh, xyz, _charges(mh))

    index = {(s.atom, s.kind): k for k, s in enumerate(sites)}
    targets = {}
    for a in mh.GetAtoms():
        if a.GetAtomicNum() == 1:
            k = index.get((a.GetNeighbors()[0].GetIdx(), "acidic H"))
        else:
            k = index.get((a.GetIdx(), "basic site (pKaH)"))
        if k is not None:
            targets[a.GetIdx()] = k
    return dict(molblock=Chem.MolToMolBlock(mh), targets=targets, **cloud)


JS = r"""
const SRC = "app/static/3Dmol-min.js";
function load3Dmol() {
  if (window.$3Dmol) return Promise.resolve(window.$3Dmol);
  if (!window.__load3Dmol) {
    window.__load3Dmol = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = SRC; s.onload = () => resolve(window.$3Dmol); s.onerror = reject;
      document.head.appendChild(s);
    });
  }
  return window.__load3Dmol;
}

const GOLD = "#f2b705";

function restyle(st) {
  const { viewer, data } = st;
  const m = viewer.getModel();
  // High-contrast element colors so the skeleton reads through the cloud.
  const cs = { prop: "elem", map: { C: "#2b2b2b", H: "#ffffff", O: "#e3160b", N: "#1f4fff", S: "#f2c200",
                                     P: "#ff8000", F: "#36c95a", Cl: "#1fbf3a", Br: "#a52a2a", I: "#7a1fa2" } };
  m.setStyle({}, { stick: { radius: 0.17, colorscheme: cs }, sphere: { scale: 0.25, colorscheme: cs } });
  // Clickable atoms read a bit larger.
  const targetIds = Object.keys(data.targets).map(Number);
  m.setStyle({ index: targetIds }, { stick: { radius: 0.17, colorscheme: cs }, sphere: { scale: 0.32, colorscheme: cs } });
  viewer.removeAllLabels();
  if (data.chosen !== null) {
    const chosen = targetIds.filter((i) => data.targets[i] === data.chosen);
    m.setStyle({ index: chosen }, { stick: { radius: 0.16, color: GOLD }, sphere: { scale: 0.45, color: GOLD } });
    // A label is drawn in front of the cloud, so the pick stays visible from any angle.
    const a = m.selectedAtoms({ index: chosen.slice(0, 1) })[0];
    if (a && data.label) {
      viewer.addLabel(data.label, {
        position: { x: a.x, y: a.y, z: a.z }, inFront: true, alignment: "bottomCenter", screenOffset: { x: 0, y: -14 },
        font: "Spectral, Georgia, serif", fontSize: 13, fontColor: "white",
        backgroundColor: "black", backgroundOpacity: 0.88, borderRadius: 9, padding: 5,
      });
    }
  }
  viewer.render();
}

function surface(st) {
  const { viewer, data, $3Dmol } = st;
  if (st.surf !== undefined) { st.surf.forEach((x) => viewer.removeShape(x)); st.surf = undefined; }
  if (!st.showSurface) { viewer.render(); return; }
  const shapes = [];
  // Faint rainbow cloud behind the dots.
  const dens = new $3Dmol.VolumeData(data.haze_density, "cube");
  const esp = new $3Dmol.VolumeData(data.haze_esp, "cube");
  const haze = viewer.addIsosurface(dens, { isoval: data.haze_iso, smoothness: 6, opacity: 0.3 });
  haze.updateStyle({ voldata: esp, volscheme: new $3Dmol.Gradient.ROYGB(-data.vmax, data.vmax) });
  shapes.push(haze);
  // Dots: tiny octahedra, grouped by color into one custom mesh per palette entry
  // (per-vertex colors render black in 3Dmol custom shapes).
  const R = 0.022;
  const oct = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
  const octF = [0,2,4, 2,1,4, 1,3,4, 3,0,4, 2,0,5, 1,2,5, 3,1,5, 0,3,5];
  const d = data.dots, groups = data.palette.map(() => ({ vertexArr: [], normalArr: [], faceArr: [] }));
  for (let i = 0, j = 0; j < data.levels.length; i += 3, j++) {
    const g = groups[data.levels[j]], base = g.vertexArr.length;
    for (const [x, y, z] of oct) {
      g.vertexArr.push({ x: d[i] + R * x, y: d[i + 1] + R * y, z: d[i + 2] + R * z });
      g.normalArr.push({ x, y, z });
    }
    for (const f of octF) g.faceArr.push(base + f);
  }
  groups.forEach((g, k) => {
    if (g.faceArr.length) shapes.push(viewer.addCustom({ ...g, color: data.palette[k], clickable: false }));
  });
  st.surf = shapes;
  viewer.render();
}

export default async function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let root = parentElement.querySelector(".v3d");
  let st = root && root.__st;
  if (!root) {
    root = document.createElement("div");
    root.className = "v3d";
    root.innerHTML = `<div class="stage"></div>
      <button class="toggle" type="button">Electrons</button>
      <div class="legend"><span>δ−</span><i></i><span>δ+</span></div>
      <div class="floor"></div>`;
    parentElement.appendChild(root);
  }
  const $3Dmol = await load3Dmol();
  if (!st) {
    const viewer = $3Dmol.createViewer(root.querySelector(".stage"),
      { backgroundColor: "white", antialias: true });
    st = root.__st = { viewer, $3Dmol, showSurface: true, molKey: null };
    // Slow idle spin until the user touches the model.
    // Gentle rocking (about ±15° around the vertical axis) until the user touches the model, so the
    // molecule stays mostly face-on.
    st.rock = null;
    st.startRock = () => {
      clearInterval(st.rock);
      let phase = 0;
      st.rock = setInterval(() => { viewer.rotate(0.35 * Math.cos(phase), "y"); phase += 0.025; }, 33);
    };
    const stop = () => { clearInterval(st.rock); st.rock = null; root.classList.remove("idle"); };
    root.addEventListener("pointerdown", stop);
    root.addEventListener("wheel", stop, { passive: true });
    root.querySelector(".toggle").onclick = (e) => {
      st.showSurface = !st.showSurface;
      e.target.classList.toggle("off", !st.showSurface);
      surface(st);
    };
  }
  st.data = data;
  const { viewer } = st;
  if (st.molKey !== data.key) {
    viewer.clear();
    st.surf = undefined;
    viewer.addModel(data.molblock, "sdf");
    viewer.getModel().setClickable({}, true, (atom) => {
      const k = st.data.targets[atom.index];
      if (k !== undefined) setTriggerValue("picked", k);
    });
    viewer.getModel().setHoverable({}, true,
      (atom) => { if (st.data.targets[atom.index] !== undefined) root.style.cursor = "pointer"; },
      () => { root.style.cursor = "grab"; });
    restyle(st);
    surface(st);
    viewer.zoomTo();
    const n = viewer.getModel().selectedAtoms({}).length;
    viewer.zoom(n < 12 ? 1.2 : n < 20 ? 1.0 : 0.9);
    st.molKey = data.key;
    if (data.chosen === null) { st.startRock(); root.classList.add("idle"); }
  } else {
    restyle(st);
  }
  viewer.resize();
  viewer.render();
}
"""

CSS = r"""
.v3d { position: relative; width: 100%; height: 460px; cursor: grab; }
.v3d .stage { position: absolute; inset: 0; z-index: 1; }
.v3d .floor {
  position: absolute; left: 24%; right: 24%; bottom: 40px; height: 30px; z-index: 2;
  pointer-events: none; mix-blend-mode: multiply;
  background: radial-gradient(ellipse at center, rgba(0,0,0,.13), rgba(0,0,0,0) 70%);
  filter: blur(4px);
}
.v3d .toggle {
  position: absolute; top: 6px; right: 6px; z-index: 5;
  font: 400 13px/1 Spectral, Georgia, serif; letter-spacing: .02em;
  background: transparent; color: #000; border: 1px solid #d9d9d9; border-radius: 999px; padding: 7px 12px 7px 14px;
  cursor: pointer; transition: all .25s ease;
}
.v3d .toggle:hover { border-color: #000; }
.v3d .toggle.off { text-decoration: line-through; }
.v3d .legend {
  position: absolute; bottom: 8px; left: 50%; transform: translateX(-50%); z-index: 5;
  display: flex; align-items: center; gap: 10px;
  font: 300 12px/1 Spectral, Georgia, serif; color: #000;
}
.v3d .legend i {
  display: block; width: 140px; height: 2px; border-radius: 1px;
  background: linear-gradient(90deg, #ff0000, #ffff00, #00ff00, #00ffff, #0000ff);
}
"""
