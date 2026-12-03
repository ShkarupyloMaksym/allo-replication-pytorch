"""Extension layouts: 42 gridworlds (16 x 16 free region, 216 free cells each) where algebraic connectivity
lambda_2 and the number of holes b1 vary nearly independently.

Construction from task T2 (project/investigation/scripts/T2/decouple_layouts.py, verified 2026-12-02:
r(lambda_2, b1_complex) = -0.099 over the 42 layouts):
- connectivity factor: 0, 1 or 2 dividing walls with a door of width 1, 2 or 4;
- hole factor: 0-10 single-cell pillars away from the border, the walls and each other;
- the free-cell count is equalised by blocking a staircase in the top-left corner (attached to the border: no hole).
b1 = b1_complex = holes of the cell complex (graph cycles minus filled unit squares), from snippets/gridworld.py.
lambda_2 here is of L = I - P (P = uniform random walk with self-loops), the Laplacian ALLO learns; it equals
the snippet's combinatorial lambda_2 / 4, so the correlations are the same.

    uv run python -m project.allo.extension_layouts     # prints the table and the correlations
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from project.allo.envs import GridEnv, walls_from_blocked
from snippets.gridworld import Grid

H = W = 16


def _layout(door: int, n_walls: int, pillars: int, seed: int) -> set[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    blocked = set()
    cols = {1: [W // 2], 2: [W // 3, 2 * W // 3]}.get(n_walls, [])
    for c in cols:
        d_top = (H - door) // 2 if door < H else H
        for r in range(H):
            if not (d_top <= r < d_top + door):
                blocked.add((r, c))
    tries, placed = 0, []
    while len(placed) < pillars and tries < 10000:
        tries += 1
        r, c = int(rng.integers(2, H - 2)), int(rng.integers(2, W - 2))
        if any(abs(c - cc) <= 1 for cc in cols):
            continue
        if any(max(abs(r - pr), abs(c - pc)) <= 2 for pr, pc in placed):
            continue
        placed.append((r, c))
    return blocked | set(placed)


def _pad(blocked: set, target_free: int) -> set:
    b = set(blocked)
    order = [(r, c) for s in range(2 * H) for r in range(H) for c in range(W) if r + c == s]
    for cell in order:
        if H * W - len(b) <= target_free:
            break
        b.add(cell)
    return b


@lru_cache(maxsize=1)
def specs() -> list[dict]:
    cfgs = [(door, nw) for nw in (0, 1, 2) for door in ((H,) if nw == 0 else (1, 2, 4))]
    raw = []
    for i, (door, nw, p) in enumerate((door, nw, p) for door, nw in cfgs for p in (0, 2, 4, 6, 8, 10)):
        raw.append((door, nw, p, _layout(door, nw, p, i)))
    target = H * W - max(len(r[3]) for r in raw)
    out = []
    for k, (door, nw, p, bl) in enumerate(raw):
        b = _pad(bl, target)
        s = Grid(H, W, blocked=b).summary()
        out.append({"id": k, "door": door, "walls": nw, "pillars": p, "blocked": sorted(b),
                    "n_states": s["V"], "b1": s["b1_complex"], "b1_graph": s["b1_graph"]})
    return out


def extension_env(k: int) -> GridEnv:
    sp = specs()[k]
    return GridEnv(f"ext-{k}", walls_from_blocked(H, W, set(map(tuple, sp["blocked"]))))


def table() -> list[dict]:
    rows = []
    for sp in specs():
        env = extension_env(sp["id"])
        lam = np.sort(np.linalg.eigvalsh(np.eye(env.n_states) - env.P))
        rows.append({k: v for k, v in sp.items() if k != "blocked"} |
                    {"lambda2": float(lam[1]), "min_gap": float(np.min(np.diff(lam[:12])))})
    return rows


if __name__ == "__main__":
    rows = table()
    lam = np.array([r["lambda2"] for r in rows]); b1 = np.array([r["b1"] for r in rows])
    print(f"n={len(rows)}  states={sorted({r['n_states'] for r in rows})}")
    print(f"r(lambda2, b1) = {np.corrcoef(lam, b1)[0, 1]:.3f}   r(log lambda2, b1) = {np.corrcoef(np.log(lam), b1)[0, 1]:.3f}")
    print(f"lambda2 {lam.min():.5f}-{lam.max():.5f}   b1 {b1.min()}-{b1.max()}")
