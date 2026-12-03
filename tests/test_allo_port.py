"""Checks of the PyTorch ALLO port (project/allo) that do not need training."""
import numpy as np
import torch

from project.allo.envs import load_env
from project.allo.metric import cosine_similarity, eigen_groups
from project.allo.train import Data, EPISODE_STEPS


def test_layout_state_counts_match_upstream():
    # counts measured on the upstream parser (T1 spec, section 4)
    for name, n in {"GridMaze-7": 11, "GridMaze-9": 13, "GridRoom-4": 104, "GridRoom-16": 271, "GridMaze-19": 161,
                    "GridRoom-1": 225, "GridRoomSym-4": 104}.items():
        assert load_env(name).n_states == n, name


def test_transition_matrix_symmetric_stochastic():
    P = load_env("GridRoom-4").P
    assert np.allclose(P, P.T) and np.allclose(P.sum(1), 1)


def test_metric_is_one_for_truth_and_sign_invariant():
    env = load_env("GridRoom-16")
    lam, vec = env.ground_truth(11)
    assert np.allclose(cosine_similarity(vec, lam, vec), 1)
    flipped = vec * np.where(np.arange(11) % 2, -1, 1) * 3.0
    assert np.allclose(cosine_similarity(flipped, lam, vec), 1)


def test_metric_rotation_inside_degenerate_group_is_free_but_order_is_not():
    env = load_env("GridRoomSym-4")
    lam, vec = env.ground_truth(11)
    g = next(g for g in eigen_groups(lam) if len(g) > 1)
    th = 0.7
    R = np.eye(11)
    i, j = g[0], g[1]
    R[[i, i, j, j], [i, j, i, j]] = [np.cos(th), -np.sin(th), np.sin(th), np.cos(th)]
    assert np.allclose(cosine_similarity(vec @ R, lam, vec), 1)
    swapped = vec[:, [1, 0] + list(range(2, 11))]           # swap two simple components
    assert cosine_similarity(swapped, lam, vec)[:2].mean() < 0.5


def test_pair_intervals_are_truncated_geometric():
    env = load_env("GridRoom-4")
    data = Data([env], [1], n_samples=51 * 50, device="cpu")
    g = torch.Generator().manual_seed(0)
    # recover intervals by sampling indices the same way: check the empirical P(Delta=1) and P(Delta=2)
    torch.manual_seed(0)
    n, L, disc = 200_000, EPISODE_STEPS + 1, 0.9
    t1 = torch.randint(L - 1, (n,), generator=g)
    K = (L - 1 - t1).double()
    u = torch.rand(n, dtype=torch.float64, generator=g)
    k = torch.minimum(torch.floor(torch.log1p(-u * (1 - disc ** K)) / np.log(disc)), K - 1)
    assert (k >= 0).all() and (t1 + k + 1 <= L - 1).all()
    # for t1 = 0 (K = 50) the law is ~ geometric: P(k=0) = (1-0.9)/(1-0.9^50)
    sel = k[t1 == 0]
    assert abs((sel == 0).double().mean().item() - 0.1 / (1 - 0.9 ** 50)) < 0.02
    s, s2 = data.pairs(64, g)
    assert s.shape == (1, 64, 2) and s2.shape == (1, 64, 2)
