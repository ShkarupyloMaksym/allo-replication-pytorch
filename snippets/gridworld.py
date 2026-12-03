"""Gridworld as a graph and as a cell complex: transition matrix, Laplacians, lambda_2, b_1.

The one object every note in notes/ talks about. A 4-connected grid of free cells, a uniform
random policy, and "bump into a wall -> stay put". Two ways to block movement:

* blocked CELLS (ALLO's GridRoom/GridMaze files: '#' tiles), and
* removed EDGES between two free cells (laprep's "walls", Giorgi et al. 2026).

    uv run python -m snippets.gridworld
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Cell = tuple[int, int]
Edge = tuple[Cell, Cell]


@dataclass
class Grid:
    rows: int
    cols: int
    blocked: set[Cell] = field(default_factory=set)       # obstacle tiles
    removed: set[Edge] = field(default_factory=set)       # walls between two free cells

    def __post_init__(self) -> None:
        self.cells: list[Cell] = [(r, c) for r in range(self.rows) for c in range(self.cols) if (r, c) not in self.blocked]
        self.index = {c: i for i, c in enumerate(self.cells)}
        self.removed = {tuple(sorted(e)) for e in self.removed}

    # ---- 0- and 1-cells -------------------------------------------------------------------
    def edges(self) -> list[Edge]:
        out = []
        for r, c in self.cells:
            for dr, dc in ((0, 1), (1, 0)):
                nb = (r + dr, c + dc)
                e = ((r, c), nb)
                if nb in self.index and e not in self.removed:
                    out.append(e)
        return out

    # ---- 2-cells: a unit square whose four corner cells are free and four sides open ------
    def faces(self) -> list[tuple[Cell, Cell, Cell, Cell]]:
        es = set(self.edges())
        out = []
        for r in range(self.rows - 1):
            for c in range(self.cols - 1):
                a, b, d, e = (r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)
                if {(a, b), (b, d), (e, d), (a, e)} <= es:
                    out.append((a, b, d, e))       # counter-clockwise in (row, col) picture
        return out

    # ---- operators ---------------------------------------------------------------------
    def adjacency(self) -> np.ndarray:
        n = len(self.cells)
        A = np.zeros((n, n))
        for u, v in self.edges():
            A[self.index[u], self.index[v]] = A[self.index[v], self.index[u]] = 1.0
        return A

    def transition_matrix(self) -> np.ndarray:
        """Uniform random policy over 4 moves; a blocked move keeps the agent in place."""
        A = self.adjacency()
        return (A + np.diag(4.0 - A.sum(1))) / 4.0         # symmetric, doubly stochastic

    def laplacian(self) -> np.ndarray:
        """Combinatorial graph Laplacian L0 = D - A = B1 B1^T. Note I - P = L0 / 4 here."""
        A = self.adjacency()
        return np.diag(A.sum(1)) - A

    def boundary_1(self) -> np.ndarray:
        """B1: edges -> vertices (|V| x |E|), edge (u, v) oriented u -> v."""
        E = self.edges()
        B = np.zeros((len(self.cells), len(E)))
        for j, (u, v) in enumerate(E):
            B[self.index[u], j], B[self.index[v], j] = -1.0, 1.0
        return B

    def boundary_2(self) -> np.ndarray:
        """B2: faces -> edges (|E| x |F|), faces oriented counter-clockwise."""
        E = self.edges()
        eidx = {e: j for j, e in enumerate(E)}
        F = self.faces()
        B = np.zeros((len(E), len(F)))
        for k, (a, b, d, e) in enumerate(F):
            for u, v in ((a, b), (b, d), (d, e), (e, a)):
                if (u, v) in eidx:
                    B[eidx[(u, v)], k] += 1.0
                else:
                    B[eidx[(v, u)], k] -= 1.0
        return B

    def hodge_1(self) -> np.ndarray:
        """Hodge 1-Laplacian L1 = B1^T B1 + B2 B2^T on edge flows."""
        B1, B2 = self.boundary_1(), self.boundary_2()
        return B1.T @ B1 + B2 @ B2.T

    # ---- invariants -------------------------------------------------------------------
    def summary(self) -> dict:
        ev = np.linalg.eigvalsh(self.laplacian())
        comps = int(np.sum(ev < 1e-9))
        V, E, F = len(self.cells), len(self.edges()), len(self.faces())
        return {
            "V": V, "E": E, "F": F, "components": comps,
            "b1_graph": E - V + comps,            # independent cycles of the graph
            "b1_complex": E - V + comps - F,      # holes, once unit squares are filled (planar: b2 = 0)
            "lambda2": float(ev[1]),              # algebraic connectivity of L0
        }


def from_ascii(text: str) -> Grid:
    """'#' = blocked cell, anything else = free. The ALLO repo's grid .txt files use the same idea."""
    lines = [ln for ln in text.strip("\n").splitlines()]
    blocked = {(r, c) for r, ln in enumerate(lines) for c, ch in enumerate(ln) if ch == "#"}
    return Grid(len(lines), max(map(len, lines)), blocked=blocked)


FOUR_ROOMS = """
.....#.....
.....#.....
...........
.....#.....
.....#.....
##.####....
.....###.##
.....#.....
.....#.....
...........
.....#.....
"""

if __name__ == "__main__":
    g = from_ascii(FOUR_ROOMS)
    s = g.summary()
    print("Four rooms:", s)
    P = g.transition_matrix()
    print("P symmetric:", np.allclose(P, P.T), "| rows sum to 1:", np.allclose(P.sum(1), 1))
    print("I - P == L0/4:", np.allclose(np.eye(len(P)) - P, g.laplacian() / 4))
    k = np.linalg.eigvalsh(g.hodge_1())
    print("dim ker L1 =", int(np.sum(k < 1e-9)), "== b1_complex =", s["b1_complex"])
