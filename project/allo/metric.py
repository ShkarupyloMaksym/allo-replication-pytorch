"""Cosine similarity between learned and true eigenvectors, as the authors compute it.

Port of `compute_cosine_similarity` and `rotate_eigenvectors`
(third_party/laplacian_dual_dynamics/src/trainer/laplacian_encoder.py:594-682, 840-879):
- the learned columns are evaluated on every free state and normalised to unit L2 norm (not centred);
- column i is compared with the i-th true eigenvector (so the ORDER matters: that is the point of ALLO);
- simple eigenvalue: |<u, phi_i>|;
- repeated eigenvalue (group of m): the m learned columns are rotated by sequential Gram-Schmidt in coefficient
  space toward the true vectors, then |<u_k, rotated_k>|;
- the headline number is the mean over the d components.
"""
from __future__ import annotations

import numpy as np


def eigen_groups(lam: np.ndarray, tol: float = 1e-9) -> list[list[int]]:
    groups: list[list[int]] = []
    for i, v in enumerate(lam):
        if groups and abs(lam[groups[-1][0]] - v) < tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _rotate(E: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Upstream rotate_eigenvectors: coefficient vectors W (m x m) by sequential Gram-Schmidt on E^T u_k."""
    cols = []
    for k in range(U.shape[1]):
        v = E.T @ U[:, k]
        if cols:
            Wm = np.stack(cols, axis=1)
            mu = np.linalg.solve(Wm.T @ Wm, Wm.T @ v)
            v = v - Wm @ mu
        cols.append(v / max(np.linalg.norm(v), 1e-12))
    return E @ np.stack(cols, axis=1)


def cosine_similarity(phi: np.ndarray, lam: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Per-component |cos| (d,) of learned phi (S, d) against true eigenvectors vec (S, d) with eigenvalues lam."""
    phi = phi / np.clip(np.linalg.norm(phi, axis=0), 1e-10, None)
    out = np.empty(vec.shape[1])
    for g in eigen_groups(lam):
        if len(g) == 1:
            out[g[0]] = abs(vec[:, g[0]] @ phi[:, g[0]])
        else:
            R = _rotate(phi[:, g], vec[:, g])
            R = R / np.clip(np.linalg.norm(R, axis=0), 1e-10, None)
            out[g] = np.abs(np.sum(vec[:, g] * R, axis=0))
    return out
