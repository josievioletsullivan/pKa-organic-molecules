"""Message-passing GNN (GINE layers + site readout) in plain PyTorch.

Each example is the protonated molecule with a flag on the site atom; the prediction is read from
that atom's final embedding concatenated with the mean over all atoms.

Solvent (v2): with n_solvents > 0 the model takes a solvent index per molecule. A learned solvent
vector is added to every atom's input embedding (so message passing is solvent-aware) and the
solvent one-hot is appended to the readout. With n_solvents = 0 the model is the v1 aqueous GNN.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem
from torch import nn

SOLVENTS = ["water", "dmso"]
_EL = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I"]
_HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
_BT = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def _oh(v, choices):
    out = [0.0] * (len(choices) + 1)
    out[choices.index(v) if v in choices else len(choices)] = 1.0
    return out


def atom_features(a: Chem.Atom, is_site: bool) -> list[float]:
    return (
        _oh(a.GetSymbol(), _EL)
        + _oh(min(a.GetDegree(), 4), [0, 1, 2, 3])
        + _oh(a.GetFormalCharge(), [-1, 0, 1])
        + _oh(min(a.GetTotalNumHs(), 3), [0, 1, 2])
        + _oh(a.GetHybridization(), _HYB)
        + [float(a.GetIsAromatic()), float(a.IsInRing()), float(is_site)]
    )


def bond_features(b: Chem.Bond) -> list[float]:
    return _oh(b.GetBondType(), _BT) + [float(b.GetIsConjugated()), float(b.IsInRing())]


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0), False))
BOND_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


@dataclass
class Graph:
    x: np.ndarray  # [n_atoms, ATOM_DIM]
    edge_index: np.ndarray  # [2, 2 * n_bonds]
    edge_attr: np.ndarray  # [2 * n_bonds, BOND_DIM]
    site: int
    solvent: int = 0  # index into SOLVENTS


def mol_to_graph(mol: Chem.Mol, site: int, solvent: str = "water") -> Graph:
    x = np.array([atom_features(a, a.GetIdx() == site) for a in mol.GetAtoms()], dtype=np.float32)
    src, dst, ea = [], [], []
    for b in mol.GetBonds():
        i, j, f = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond_features(b)
        src += [i, j]
        dst += [j, i]
        ea += [f, f]
    ei = np.array([src, dst], dtype=np.int64).reshape(2, -1)
    ea = np.array(ea, dtype=np.float32).reshape(-1, BOND_DIM)
    return Graph(x, ei, ea, site, SOLVENTS.index(solvent))


def collate(graphs: list[Graph]):
    xs, eis, eas, sites, batch = [], [], [], [], []
    off = 0
    for k, g in enumerate(graphs):
        xs.append(g.x)
        eis.append(g.edge_index + off)
        eas.append(g.edge_attr)
        sites.append(g.site + off)
        batch.append(np.full(len(g.x), k, dtype=np.int64))
        off += len(g.x)
    return (
        torch.from_numpy(np.concatenate(xs)),
        torch.from_numpy(np.concatenate(eis, axis=1)),
        torch.from_numpy(np.concatenate(eas)),
        torch.tensor(sites),
        torch.from_numpy(np.concatenate(batch)),
        torch.tensor([g.solvent for g in graphs]),
    )


class GINELayer(nn.Module):
    """h_v' = MLP((1 + eps) h_v + sum_{u in N(v)} ReLU(h_u + W_e e_uv))"""

    def __init__(self, dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge = nn.Linear(BOND_DIM, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        msg = torch.relu(h[src] + self.edge(edge_attr))
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        return self.mlp((1 + self.eps) * h + agg)


class SiteGNN(nn.Module):
    def __init__(self, dim: int = 128, layers: int = 4, dropout: float = 0.1, n_solvents: int = 0):
        super().__init__()
        self.n_solvents = n_solvents
        self.inp = nn.Linear(ATOM_DIM, dim)
        if n_solvents:
            self.solv = nn.Embedding(n_solvents, dim)
        self.layers = nn.ModuleList(GINELayer(dim) for _ in range(layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(dim) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * dim + n_solvents, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward(self, x, edge_index, edge_attr, site, batch, solvent=None):
        h = self.inp(x)
        if self.n_solvents:
            h = h + self.solv(solvent)[batch]
        for layer, norm in zip(self.layers, self.norms):
            h = h + self.drop(torch.relu(norm(layer(h, edge_index, edge_attr))))  # residual
        n_graphs = site.shape[0]
        counts = torch.zeros(n_graphs).index_add_(0, batch, torch.ones(len(batch))).clamp(min=1)
        mean = torch.zeros(n_graphs, h.shape[1]).index_add_(0, batch, h) / counts[:, None]
        parts = [h[site], mean]
        if self.n_solvents:
            parts.append(nn.functional.one_hot(solvent, self.n_solvents).float())
        return self.head(torch.cat(parts, dim=1)).squeeze(1)
