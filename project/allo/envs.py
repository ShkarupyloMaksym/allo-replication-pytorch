"""Gridworlds and their ground-truth Laplacian eigenvectors.

Port of the authors' environment logic (third_party/laplacian_dual_dynamics, MIT):
- layout files: 'X'/'x' = wall, anything else = free (src/env/grid/utils.py:15-30); rows whose length differs
  from the first row are skipped, as upstream does;
- 4 actions, deterministic moves, a blocked move leaves the agent in place (grid.py:204-210);
- state input = (row, col) / (H, W) - 0.5, H and W including the wall border (src/env/wrapper/norm_obs.py:60-65);
- ground truth = top-d eigenvectors of the one-step uniform-random-walk matrix P (grid.py:411-466),
  i.e. the d smallest of the Laplacian L = I - P. We use float64 numpy eigh instead of 256-bit flint.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

LAYOUT_DIR = Path(__file__).resolve().parent / "layouts"
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))


def parse_layout(text: str) -> np.ndarray:
    """Wall mask (H, W), True = wall."""
    lines = [ln.rstrip("\n") for ln in text.splitlines() if ln.strip("\n") != ""]
    width = len(lines[0])
    rows = [ln for ln in lines if len(ln) == width]
    return np.array([[ch in "Xx" for ch in row] for row in rows], dtype=bool)


def walls_from_blocked(h: int, w: int, blocked: set[tuple[int, int]]) -> np.ndarray:
    """Wall mask for an h x w free region with `blocked` interior cells, plus a one-cell wall border."""
    m = np.ones((h + 2, w + 2), dtype=bool)
    m[1:-1, 1:-1] = False
    for r, c in blocked:
        m[r + 1, c + 1] = True
    return m


@dataclass
class GridEnv:
    name: str
    walls: np.ndarray  # (H, W) bool

    @cached_property
    def cells(self) -> np.ndarray:
        """Free cells in row-major order, (S, 2) of (row, col)."""
        return np.argwhere(~self.walls)

    @property
    def n_states(self) -> int:
        return len(self.cells)

    @cached_property
    def next_state(self) -> np.ndarray:
        """(S, 4) index of the state reached by each action."""
        index = -np.ones(self.walls.shape, dtype=np.int64)
        index[tuple(self.cells.T)] = np.arange(self.n_states)
        H, W = self.walls.shape
        out = np.empty((self.n_states, 4), dtype=np.int64)
        for s, (r, c) in enumerate(self.cells):
            for a, (dr, dc) in enumerate(MOVES):
                rr, cc = r + dr, c + dc
                ok = 0 <= rr < H and 0 <= cc < W and not self.walls[rr, cc]
                out[s, a] = index[rr, cc] if ok else s
        return out

    @cached_property
    def P(self) -> np.ndarray:
        """Uniform-random-policy transition matrix (S, S). Symmetric: every blocked move is a self-loop."""
        P = np.zeros((self.n_states, self.n_states))
        for a in range(4):
            np.add.at(P, (np.arange(self.n_states), self.next_state[:, a]), 0.25)
        return P

    @cached_property
    def xy(self) -> np.ndarray:
        H, W = self.walls.shape
        return (self.cells / np.array([H, W]) - 0.5).astype(np.float32)

    def ground_truth(self, d: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-d eigenvalues of P (descending) and unit eigenvectors (S, d), first non-zero entry positive."""
        assert np.allclose(self.P, self.P.T), "P must be symmetric"
        lam, vec = np.linalg.eigh(self.P)
        order = np.argsort(-lam, kind="stable")[:d]
        lam, vec = lam[order], vec[:, order]
        for j in range(vec.shape[1]):
            nz = np.flatnonzero(np.abs(vec[:, j]) > 1e-10)
            if nz.size and vec[nz[0], j] < 0:
                vec[:, j] *= -1
        return lam, vec / np.linalg.norm(vec, axis=0)


def load_env(name: str) -> GridEnv:
    """A paper environment ('GridRoom-16') or an extension layout ('ext-<k>', see extension_layouts.py)."""
    if name.startswith("ext-"):
        from project.allo.extension_layouts import extension_env
        return extension_env(int(name[4:]))
    return GridEnv(name, parse_layout((LAYOUT_DIR / f"{name}.txt").read_text()))
