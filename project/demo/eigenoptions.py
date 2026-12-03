"""D: agent demo with eigenoptions built from true / ALLO / GGDO eigenvectors (pre-registered 2026-12-02 22:44).

Option (i, sign): value iteration on the KNOWN deterministic dynamics with intrinsic reward r(s, s') = sign * (e_i(s') - e_i(s)),
gamma = 0.99, V(s) = max(0, max_a Q(s, a)); the option terminates where max_a Q <= 0 (Machado et al. 2017). This is planning:
the learned part is the representation e_i. Agent: uniform over 4 primitives + 8 options (i = 2..5, both signs); an option not
executable at the current state (terminal there) is not offered. Metric: distinct states visited in 1000 primitive steps.

    uv run python -m project.demo.eigenoptions            # oracle + primitives (always); learned arms once checkpoints exist
    uv run python -m project.demo.eigenoptions --gif      # also a rollout GIF for the defense
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from project.allo.envs import GridEnv, load_env
from project.allo.train import BatchedMLP, permute

ROOT = Path(__file__).resolve().parents[2]
GAMMA, STEPS, EPISODES, OPTION_CAP = 0.99, 1000, 200, 200
COMPONENTS = (1, 2, 3, 4)  # 0-based: e_2 .. e_5 (e_1 is constant)


def learned_vectors(run: str, env_name: str, seed: int, d: int = 11) -> np.ndarray | None:
    p = ROOT / "runs" / run / "final.pt"
    if not p.exists():
        return None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    members = [tuple(m) for m in ck["members"]]
    m = members.index((env_name, seed))
    seeds = [s for _, s in members]
    model = BatchedMLP(seeds, d)
    model.load_state_dict(ck["model"])
    env = load_env(env_name)
    x = torch.as_tensor(env.xy)[None].expand(len(members), -1, -1).contiguous()
    perm = ck.get("perm", torch.arange(d).repeat(len(members), 1))
    with torch.no_grad():
        phi = permute(model(x), perm)[m].numpy()
    return phi / np.linalg.norm(phi, axis=0)


def option_policies(env: GridEnv, vecs: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(greedy action per state, terminal mask)] for each (component, sign)."""
    nxt = env.next_state
    out = []
    for i in COMPONENTS:
        for sign in (1.0, -1.0):
            e = sign * vecs[:, i]
            r = e[nxt] - e[:, None]                          # (S, 4)
            V = np.zeros(env.n_states)
            for _ in range(5000):
                Q = r + GAMMA * V[nxt]
                V_new = np.maximum(0.0, Q.max(1))
                if np.max(np.abs(V_new - V)) < 1e-10:
                    break
                V = V_new
            Q = r + GAMMA * V[nxt]
            out.append((Q.argmax(1), Q.max(1) <= 1e-9))
    return out


def explore(env: GridEnv, options, rng: np.random.Generator, trace: bool = False):
    nxt = env.next_state
    s = int(rng.integers(env.n_states))
    seen, steps, path = {s}, 0, [(s, -1)]
    while steps < STEPS:
        choices = list(range(4)) + [4 + k for k, (_, term) in enumerate(options) if not term[s]]
        c = choices[int(rng.integers(len(choices)))]
        if c < 4:
            s = int(nxt[s, c]); steps += 1; seen.add(s)
            if trace: path.append((s, -1))
        else:
            act, term = options[c - 4]
            for _ in range(OPTION_CAP):
                if term[s] or steps >= STEPS:
                    break
                s = int(nxt[s, act[s]]); steps += 1; seen.add(s)
                if trace: path.append((s, c - 4))
    return (len(seen), path) if trace else len(seen)


def arm_score(env, vecs, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    opts = option_policies(env, vecs) if vecs is not None else []
    v = np.array([explore(env, opts, rng) for _ in range(EPISODES)])
    return {"mean_visited": float(v.mean()), "sd": float(v.std(ddof=1)), "n_states": env.n_states,
            "frac_visited": float(v.mean() / env.n_states)}


def gif(env: GridEnv, vecs: np.ndarray, out: Path, seed: int = 1, cell: int = 22) -> None:
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    _, path = explore(env, option_policies(env, vecs), rng, trace=True)
    H, W = env.walls.shape
    pal = [(214, 93, 14), (69, 133, 136), (152, 151, 26), (177, 98, 134)]
    frames, visited = [], set()
    for t, (s, opt) in enumerate(path[:400]):
        visited.add(s)
        if t % 2:
            continue
        im = Image.new("RGB", (W * cell, H * cell + 26), (251, 241, 199))
        d = ImageDraw.Draw(im)
        for r in range(H):
            for c in range(W):
                if env.walls[r, c]:
                    d.rectangle([c * cell, r * cell, (c + 1) * cell - 1, (r + 1) * cell - 1], fill=(60, 56, 54))
        for v in visited:
            r, c = env.cells[v]
            d.rectangle([c * cell + 2, r * cell + 2, (c + 1) * cell - 3, (r + 1) * cell - 3], fill=(235, 219, 178))
        r, c = env.cells[s]
        col = (40, 40, 40) if opt < 0 else pal[(opt // 2) % 4]
        d.ellipse([c * cell + 3, r * cell + 3, (c + 1) * cell - 4, (r + 1) * cell - 4], fill=col)
        label = "primitive action" if opt < 0 else f"option e{COMPONENTS[opt // 2] + 1}{'+' if opt % 2 == 0 else '-'}"
        d.text((6, H * cell + 6), f"step {t}  visited {len(visited)}/{env.n_states}  {label}", fill=(60, 56, 54))
        frames.append(im)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=60, loop=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--seed", type=int, default=2607)
    a = ap.parse_args()
    res = {}
    for name in ("GridRoom-4", "GridRoom-16"):
        env = load_env(name)
        _, true_vecs = env.ground_truth(11)
        arms = {"primitives": None, "oracle": true_vecs,
                "allo": learned_vectors("R_perm_allo", name, a.seed),
                "ggdo": learned_vectors("R_perm_ggdo", name, a.seed)}
        res[name] = {k: (arm_score(env, v) if (v is not None or k == "primitives") else "checkpoint missing")
                     for k, v in arms.items()}
        for k, v in res[name].items():
            print(f"{name:12s} {k:10s} {v if isinstance(v, str) else f'{v['mean_visited']:.1f} ± {v['sd']:.1f} of {v['n_states']}'}")
        if a.gif:
            vecs = arms["allo"] if arms["allo"] is not None else true_vecs
            tag = "allo" if arms["allo"] is not None else "oracle"
            gif(env, vecs, ROOT / "project/demo" / f"rollout_{name}_{tag}.gif")
    (ROOT / "project/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "project/results/demo.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
