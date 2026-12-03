"""ALLO and GGDO in PyTorch: a faithful port of the authors' JAX code, trained as a batch of independent members.

Spec with file:line references: project/investigation/tasks/T1-allo-spec.md (ALLO) and src/trainer/cqp.py (GGDO).
One process trains M members (env x seed) at once: every tensor carries a leading member axis, the loss is the
SUM of the members' losses, and Adam is elementwise, so no member's gradient depends on another's. The members DO share one
minibatch-index stream (seeded by the member set), so a member's trajectory differs from a solo run with the same seed.

Per member, per gradient step (batch n = 1024 for each of the four batches):
  pairs (s, s'):   episode ~ U, t1 ~ U{0..49}, s' = state Delta steps later, P(Delta = m) ~ 0.9^(m-1), truncated
  x1, x2:          two independent batches of states, episode ~ U, t ~ U{0..50}
  ALLO:  graph = sum_i mean (phi_i(s) - phi_i(s'))^2
         e_k = tril(phi(x_k)^T sg(phi(x_k)) / n - I),  e_bar = (e1 + e2)/2,  q = e1 * e2
         loss = graph + sum(sg(beta) * e_bar) + sg(b) * sum(q)
         after the step: beta <- tril(clip(beta + lr_duals * e_bar, +-100));
                         qbar <- EMA_0.1(q);  b <- clip(b + lr_barrier * mean(max(qbar, 0)), 0, 1e4)
  GGDO:  graph = sum_i c_i mean (phi_i(s) - phi_i(s'))^2,  c = (d, d-1, ..., 1)
         e_k = phi(x_k)^T phi(x_k) / n - I  (no stop-gradient, full matrix),  C_ij = min(c_i, c_j)
         loss = graph + b * d^2 * sum(C * e1 * e2) / sum(C),  b = 2 fixed (lr_barrier = 0 in exp2.sh)

    uv run python -m project.allo.train --name smoke --algo allo --envs GridRoom-4 --seeds 2607 --steps 2000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from project.allo.envs import GridEnv, load_env
from project.allo.metric import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
EPISODE_STEPS = 50  # max_episode_steps; episodes hold 51 states
# First 10 seeds of the authors' seed_list_minimal_1.txt (T1 spec, section 3).
PAPER_SEEDS = (2607, 5719, 5390, 1384, 6484, 1269, 5929, 8269, 398, 986)


# ----------------------------------------------------------------------------------------------- data
def collect_episodes(env: GridEnv, n_episodes: int, gen: torch.Generator) -> torch.Tensor:
    """(n_episodes, 51) state indices of uniform-random-policy episodes from uniform start states."""
    nxt = torch.as_tensor(env.next_state)
    s = torch.randint(env.n_states, (n_episodes,), generator=gen)
    out = [s]
    for _ in range(EPISODE_STEPS):
        a = torch.randint(4, (n_episodes,), generator=gen)
        s = nxt[s, a]
        out.append(s)
    return torch.stack(out, 1)


class Data:
    """Member-stacked episode buffers and xy lookup tables on the device."""

    def __init__(self, envs: list[GridEnv], seeds: list[int], n_samples: int, device: str):
        self.M = len(envs)
        self.n_ep = n_samples // (EPISODE_STEPS + 1)
        self.L = EPISODE_STEPS + 1
        eps, xy = [], []
        s_max = max(e.n_states for e in envs)
        for env, seed in zip(envs, seeds):
            g = torch.Generator().manual_seed(seed)
            eps.append(collect_episodes(env, self.n_ep, g).to(torch.int16).reshape(-1))
            pad = np.zeros((s_max, 2), np.float32)
            pad[: env.n_states] = env.xy
            xy.append(torch.as_tensor(pad))
        self.states = torch.stack(eps).to(device)          # (M, n_ep * 51) int16
        self.xy = torch.stack(xy).to(device)                # (M, S_max, 2)
        self.device = device

    def _lookup(self, flat_idx: torch.Tensor) -> torch.Tensor:
        s = torch.gather(self.states, 1, flat_idx).long()   # (M, B)
        return torch.gather(self.xy, 1, s.unsqueeze(-1).expand(-1, -1, 2))

    def pairs(self, B: int, g: torch.Generator, discount: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
        kw = dict(generator=g, device=self.device)
        ep = torch.randint(self.n_ep, (self.M, B), **kw)
        t1 = torch.randint(self.L - 1, (self.M, B), **kw)                       # 0..49
        K = (self.L - 1 - t1).double()                                          # values k in 0..K-1
        u = torch.rand((self.M, B), dtype=torch.float64, **kw)
        k = torch.floor(torch.log1p(-u * (1 - discount ** K)) / math.log(discount))
        k = torch.minimum(k, K - 1).long()                                      # truncated geometric
        t2 = t1 + k + 1
        base = ep * self.L
        return self._lookup(base + t1), self._lookup(base + t2)

    def states_batch(self, B: int, g: torch.Generator) -> torch.Tensor:
        kw = dict(generator=g, device=self.device)
        ep = torch.randint(self.n_ep, (self.M, B), **kw)
        t = torch.randint(self.L, (self.M, B), **kw)
        return self._lookup(ep * self.L + t)


# ---------------------------------------------------------------------------------------------- model
class BatchedMLP(torch.nn.Module):
    """M independent MLPs 2 -> 256 -> 256 -> 256 -> d (ReLU), haiku init: truncnormal(1/sqrt(fan_in), +-2 sd), zero bias."""

    def __init__(self, seeds: list[int], d: int, hidden=(256, 256, 256), d_in: int = 2, init: str = "per-layer"):
        # init="legacy": seed*1000 + fan_out + fan_in, as in every run before 2026-12-03. Both 256x256 hidden layers then get
        # the SAME initial weights (found in the 2026-12-03 review). init="per-layer": seed*1000 + layer index, all distinct.
        super().__init__()
        dims = (d_in, *hidden, d)
        self.W = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for li, (fan_in, fan_out) in enumerate(zip(dims[:-1], dims[1:])):
            sd = 1 / math.sqrt(fan_in)
            ws = []
            for seed in seeds:
                g = torch.Generator().manual_seed(seed * 1000 + (fan_out + fan_in if init == "legacy" else li))
                w = torch.empty(fan_in, fan_out)
                torch.nn.init.trunc_normal_(w, std=sd, a=-2 * sd, b=2 * sd, generator=g)
                ws.append(w)
            self.W.append(torch.nn.Parameter(torch.stack(ws)))
            self.b.append(torch.nn.Parameter(torch.zeros(len(seeds), 1, fan_out)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x (M, N, 2)
        n = len(self.W)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, W)
            if i < n - 1:
                x = torch.relu(x)
        return x


# ---------------------------------------------------------------------------------------------- losses
class Objective:
    def __init__(self, algo: str, M: int, d: int, device: str, b0: float, lr_barrier: float, lr_duals: float):
        self.algo, self.d = algo, d
        self.I = torch.eye(d, device=device)
        self.b = torch.full((M,), b0, device=device)
        self.lr_barrier, self.lr_duals = lr_barrier, lr_duals
        self.beta = torch.zeros(M, d, d, device=device)
        self.qbar = torch.zeros(M, d, d, device=device)
        self.first = True
        c = torch.arange(d, 0, -1, device=device, dtype=torch.float32)
        self.c = c
        self.C = torch.minimum(c[:, None], c[None, :])

    def loss(self, phi_s, phi_s2, phi_1, phi_2) -> tuple[torch.Tensor, dict]:
        n = phi_1.shape[1]
        sq = ((phi_s - phi_s2) ** 2).mean(1)                       # (M, d)
        if self.algo == "allo":
            graph = sq.sum(-1)
            G1 = torch.bmm(phi_1.transpose(1, 2), phi_1.detach()) / n
            G2 = torch.bmm(phi_2.transpose(1, 2), phi_2.detach()) / n
            e1, e2 = torch.tril(G1 - self.I), torch.tril(G2 - self.I)
            e_bar, q = 0.5 * (e1 + e2), e1 * e2
            dual = (self.beta * e_bar).sum((1, 2))
            barrier = self.b * q.sum((1, 2))
            self._pending = (e_bar.detach(), q.detach())
        else:  # ggdo (cqp)
            graph = sq @ self.c
            G1 = torch.bmm(phi_1.transpose(1, 2), phi_1) / n
            G2 = torch.bmm(phi_2.transpose(1, 2), phi_2) / n
            q = (G1 - self.I) * (G2 - self.I)
            dual = torch.zeros_like(graph)
            barrier = self.b * self.d ** 2 * (self.C * q).sum((1, 2)) / self.C.sum()
            self._pending = None
        total = graph + dual + barrier
        return total.sum(), {"graph": graph.detach(), "dual": dual.detach(), "barrier": barrier.detach()}

    @torch.no_grad()
    def post_step(self):
        if self._pending is None:
            return
        e_bar, q = self._pending
        rate = 1.0 if self.first else 0.1
        self.first = False
        self.qbar += rate * (q - self.qbar)
        self.beta = torch.tril(torch.clamp(self.beta + self.lr_duals * e_bar, -100, 100))
        inc = torch.clamp(self.qbar, min=0).mean((1, 2))
        self.b = torch.clamp(self.b + self.lr_barrier * inc, 0, 1e4)


# ---------------------------------------------------------------------------------------------- run
def permute(phi: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Upstream permute_representations: column j of what the loss sees = network column perm[j], per member."""
    return torch.gather(phi, 2, perm[:, None, :].expand(-1, phi.shape[1], -1))


def evaluate(model: BatchedMLP, data: Data, envs: list[GridEnv], truth: list, perm: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        phi = permute(model(data.xy), perm).cpu().numpy()           # (M, S_max, d)
    return np.stack([cosine_similarity(phi[m, : e.n_states], *truth[m]) for m, e in enumerate(envs)])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--algo", choices=["allo", "ggdo"], required=True)
    ap.add_argument("--envs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(PAPER_SEEDS[:5]))
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--n-samples", type=int, default=3_000_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--d", type=int, default=11)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--b0", type=float, default=None, help="default: 0.5 for allo, 2.0 for ggdo (exp2.sh)")
    ap.add_argument("--lr-barrier", type=float, default=None, help="default: 0.01 for allo, 0 for ggdo (exp2.sh)")
    ap.add_argument("--lr-duals", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--snapshot-every", type=int, default=0,
                    help="save phi on every state of each member's env this often (for the video); 0 = off")
    ap.add_argument("--init", choices=["legacy", "per-layer"], default="per-layer",
                    help="legacy = init of all runs before 2026-12-03 (hidden layers 2 and 3 identical)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--permute-every", type=int, default=0,
                    help="upstream permute_step: re-draw a random column permutation every N steps (0 = never). "
                         "exp2.sh (Table 1) inherits 20000 from al.yaml/cqp.yaml")
    ap.add_argument("--ckpt-seconds", type=float, default=120, help="save resume.pt at most this often")
    ap.add_argument("--precision", choices=["highest", "high"], default="highest",
                    help="float32 matmul precision; 'high' = TF32 on Ampere+ (JAX's default on GPU)")
    a = ap.parse_args(argv)
    torch.set_float32_matmul_precision(a.precision)
    b0 = a.b0 if a.b0 is not None else (0.5 if a.algo == "allo" else 2.0)
    lr_b = a.lr_barrier if a.lr_barrier is not None else (0.01 if a.algo == "allo" else 0.0)

    members = [(e, s) for e in a.envs for s in a.seeds]
    envs_by_name = {n: load_env(n) for n in a.envs}
    envs = [envs_by_name[e] for e, _ in members]
    seeds = [s for _, s in members]
    truth = [envs_by_name[e].ground_truth(a.d) for e, _ in members]
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(a), b0=b0, lr_barrier=lr_b, members=members, torch=torch.__version__,
               n_states={n: e.n_states for n, e in envs_by_name.items()})
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    torch.manual_seed(seeds[0])
    gen = torch.Generator(device=a.device).manual_seed(int(np.sum(seeds)) % (2**31))
    t0 = time.time()
    data = Data(envs, seeds, a.n_samples, a.device)
    model = BatchedMLP(seeds, a.d, init=a.init).to(a.device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    obj = Objective(a.algo, len(members), a.d, a.device, b0, lr_b, a.lr_duals)
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:  # e.g. an image without tensorboard: keep training, skip the event files
        class SummaryWriter:  # noqa: D401
            def __init__(self, *a, **k): pass
            def add_scalar(self, *a, **k): pass
            def close(self): pass
    curve, start = [], 1
    M = len(members)
    perm = torch.arange(a.d, device=a.device).repeat(M, 1)
    perm_gens = [torch.Generator().manual_seed(sd + 7919) for sd in seeds]
    ckpt_path = out / "resume.pt"
    if ckpt_path.exists():  # resume after an interruption (power cut, reboot): state is restored exactly
        ck = torch.load(ckpt_path, map_location=a.device, weights_only=False)
        assert ck["members"] == members, "resume.pt belongs to a different member set"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        obj.b, obj.beta, obj.qbar, obj.first = ck["b"], ck["beta"], ck["qbar"], ck["first"]
        gen.set_state(ck["gen"].cpu() if hasattr(ck["gen"], "cpu") else ck["gen"])
        curve, start = ck["curve"], ck["step"] + 1
        perm = ck["perm"].to(a.device)
        for g_, st in zip(perm_gens, ck["perm_gens"]):
            g_.set_state(st.cpu())  # CPU generators need CPU state, whatever map_location did
        print(f"[{a.name}] resumed at step {start}", flush=True)
    tb = SummaryWriter(str(out / "tb"), purge_step=start)
    snaps = []
    env_of = {e.name: e for e in envs}

    def snapshot(step):  # phi on all free cells, per member, in the current (permuted) column order
        with torch.no_grad():
            for name in dict.fromkeys(e for e, _ in members):
                idx = [m for m, (e, _) in enumerate(members) if e == name]
                x = torch.as_tensor(env_of[name].xy, dtype=torch.float32, device=a.device)[None].expand(M, -1, -1)
                ph = permute(model(x.contiguous()), perm).cpu().numpy()
                snaps.append({"step": step, "phi": {m: ph[m] for m in idx}})
    print(f"[{a.name}] {len(members)} members, setup {time.time() - t0:.1f}s", flush=True)
    t0 = last_ckpt = time.time()
    for step in range(start, a.steps + 1):
        # upstream: at (step_idx+1) % permute_step == 0 a new permutation is drawn and used from that step on;
        # the draw at the very last step is skipped (it would only affect one update and is never scored).
        if a.permute_every and (step % a.permute_every == 0) and step < a.steps:
            perm = torch.stack([torch.randperm(a.d, generator=g_) for g_ in perm_gens]).to(a.device)
        s, s2 = data.pairs(a.batch, gen)
        x1, x2 = data.states_batch(a.batch, gen), data.states_batch(a.batch, gen)
        phi = permute(model(torch.cat([s, s2, x1, x2], 1)), perm)
        B = a.batch
        loss, parts = obj.loss(phi[:, :B], phi[:, B:2 * B], phi[:, 2 * B:3 * B], phi[:, 3 * B:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        obj.post_step()
        if a.snapshot_every and (step % a.snapshot_every == 0 or step == 1):
            snapshot(step)
        if step % a.eval_every == 0 or step == a.steps:
            cos = evaluate(model, data, envs, truth, perm)           # (M, d)
            mean = cos.mean(1)
            row = {"step": step, "wall_s": round(time.time() - t0, 1), "cos": mean.round(5).tolist(),
                   "barrier": obj.b.cpu().numpy().round(4).tolist()}
            curve.append(row)
            for m, (e, sd) in enumerate(members):
                tag = f"{e}/seed{sd}"
                tb.add_scalar(f"cos_sim/{tag}", mean[m], step)
                tb.add_scalar(f"graph_loss/{tag}", parts["graph"][m].item(), step)
                tb.add_scalar(f"barrier_coef/{tag}", obj.b[m].item(), step)
            print(f"[{a.name}] step {step} {time.time() - t0:.0f}s mean cos {mean.mean():.4f} "
                  f"min {mean.min():.4f}", flush=True)
        if time.time() - last_ckpt > a.ckpt_seconds and step < a.steps:
            tmp = out / "resume.pt.tmp"
            torch.save({"step": step, "members": members, "model": model.state_dict(), "opt": opt.state_dict(),
                        "b": obj.b, "beta": obj.beta, "qbar": obj.qbar, "first": obj.first,
                        "gen": gen.get_state(), "curve": curve, "perm": perm.cpu(),
                        "perm_gens": [g_.get_state() for g_ in perm_gens]}, tmp)
            tmp.replace(ckpt_path)  # atomic: a cut mid-write never corrupts the last good checkpoint
            last_ckpt = time.time()
    tb.close()
    if snaps:
        torch.save({"members": members, "snaps": snaps}, out / "snapshots.pt")
    cos = evaluate(model, data, envs, truth, perm)
    # Lemma 2's read-out -beta/2, kept for comparability with earlier results.json files. In code units the graph term has
    # no 1/2, so beta* = -4 lambda~ and the paper's Table 3 matches -beta/4 = beta_eig_est / 2 (post hoc, 2026-12-03;
    # project/analysis/analyze.py eig_compare). lambda~ is the eigenvalue of I - P~ (Delta-mixture), not of I - P.
    eig_est = (-torch.diagonal(obj.beta, dim1=1, dim2=2) / 2).cpu().numpy() if a.algo == "allo" else None
    results = []
    for m, (e, sd) in enumerate(members):
        results.append({"env": e, "seed": sd, "algo": a.algo, "cos_sim": float(cos[m].mean()),
                        "cos_per_component": cos[m].round(6).tolist(),
                        "true_eigvals_P": truth[m][0].round(8).tolist(),
                        "beta_eig_est": None if eig_est is None else eig_est[m].round(8).tolist(),
                        "final_barrier": float(obj.b[m])})
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "curve.json").write_text(json.dumps(curve))
    torch.save({"model": model.state_dict(), "beta": obj.beta.cpu(), "b": obj.b.cpu(), "members": members,
                "perm": perm.cpu(), "config": cfg}, out / "final.pt")
    ckpt_path.unlink(missing_ok=True)
    print(f"[{a.name}] done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
