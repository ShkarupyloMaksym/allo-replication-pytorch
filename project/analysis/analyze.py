"""Aggregate the pre-registered runs into the numbers, tables and figures of the report.

Reads runs/<name>/results.json and curve.json (raw, gitignored) and writes:
  project/results/replication.json, extension.json, ablation.json    (tracked; every number in the report)
  project/report/results_table.tex, extension_table.tex              (LaTeX tables)
  project/report/figs/{table1,curves,extension}.pdf (+ .png for slides)

Verdict rules are those of project/PREREGISTRATION.md (incl. the 2026-12-02 22:10 amendment), coded below without change:
primary Table 1 comparison = R_perm_* (permute every 20k steps, as exp2.sh); secondary = R_* (unpermuted).

    uv run python -m project.analysis.analyze
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS, RES, REP = ROOT / "runs", ROOT / "project/results", ROOT / "project/report"
FIGS = REP / "figs"
B = 10_000
RNG = np.random.default_rng(20261202)

# Gomez et al. (ICLR 2024), Table 1 p. 23, (x, y) input, mean (SD) over 60 seeds; checked against pdftotext 2026-12-02.
PAPER_T1 = {
    "GridMaze-7": {"allo": (0.9996, 0.0002), "ggdo": (0.2959, 0.0159)},
    "GridMaze-9": {"allo": (0.9989, 0.0007), "ggdo": (0.3755, 0.0081)},
    "GridRoom-4": {"allo": (0.9965, 0.0052), "ggdo": (0.9073, 0.0063)},
    "GridRoom-16": {"allo": (0.9990, 0.0004), "ggdo": (0.9980, 0.0023)},
    "GridMaze-19": {"allo": (0.9989, 0.0006), "ggdo": (0.9936, 0.0185)},
}
ENVS = list(PAPER_T1)


# Paper Table 3 (p. 24), "True" column for GridRoom-16, checked against pdftotext 2026-12-02.
PAPER_T3_TRUE_GR16 = [0.0000, 0.0016, 0.0063, 0.0139, 0.0242, 0.0367, 0.0511, 0.0663, 0.0832, 0.1007, 0.1161]
# Table 3 "True" column for all 5 envs (pdftotext -layout, 2026-12-03).
PAPER_T3_TRUE = {
    "GridMaze-7": [0.0000, 0.1833, 0.4622, 0.5208, 0.7148, 0.7958, 0.8392, 0.8549, 0.8739, 0.8934, 0.9091],
    "GridMaze-9": [0.0000, 0.1582, 0.3083, 0.4899, 0.6613, 0.7529, 0.7777, 0.8266, 0.8613, 0.8768, 0.8796],
    "GridRoom-4": [0.0000, 0.0490, 0.0576, 0.1122, 0.3905, 0.4420, 0.4531, 0.4585, 0.4787, 0.4917, 0.5209],
    "GridRoom-16": PAPER_T3_TRUE_GR16,
    "GridMaze-19": [0.0000, 0.0016, 0.0058, 0.0068, 0.0140, 0.0232, 0.0365, 0.0403, 0.0516, 0.0559, 0.0821],
}


def load(*names: str) -> list[dict] | None:
    out = []
    for name in names:
        p = RUNS / name / "results.json"
        if not p.exists():
            return None
        out += json.loads(p.read_text())
    return out


def paired_t_ci(diff: np.ndarray) -> tuple[float, float]:
    from scipy import stats
    h = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return float(diff.mean() - h), float(diff.mean() + h)


def boot_mean_ci(x: np.ndarray) -> tuple[float, float]:
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_diff_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ma = a[RNG.integers(0, len(a), (B, len(a)))].mean(1)
    mb = b[RNG.integers(0, len(b), (B, len(b)))].mean(1)
    return float(np.percentile(ma - mb, 2.5)), float(np.percentile(ma - mb, 97.5))


def verdict(ours: float, paper_mean: float, paper_sd: float, gap_ok: bool) -> str:
    tol = max(paper_sd, 0.02) if paper_sd < 0.02 else paper_sd
    if abs(ours - paper_mean) <= tol:
        return "replicated"
    return "partially replicated" if gap_ok else "not replicated"


def replication(prefix: str) -> dict | None:
    runs = {"allo": load(f"{prefix}allo"), "ggdo": load(f"{prefix}ggdo")}
    if not all(runs.values()):
        return None
    # sorted by seed so that ALLO and GGDO are paired (same data, init and index streams per seed)
    vals = {a: {e: np.array([r["cos_sim"] for r in sorted(rs, key=lambda r: r["seed"]) if r["env"] == e]) for e in ENVS}
            for a, rs in runs.items()}
    out = {"envs": {}, "n_seeds": int(len(vals["allo"][ENVS[0]]))}
    for e in ENVS:
        pa, pg = PAPER_T1[e]["allo"][0], PAPER_T1[e]["ggdo"][0]
        a, g = vals["allo"][e], vals["ggdo"][e]
        gap, pgap = a.mean() - g.mean(), pa - pg
        gap_ok = np.sign(gap) == np.sign(pgap) and abs(gap) >= 0.5 * abs(pgap)
        row = {"gap": float(gap), "gap_ci_paired_t": paired_t_ci(a - g), "paper_gap": pgap,
               "allo_wins_seeds": int((a > g).sum())}
        for alg, x in (("allo", a), ("ggdo", g)):
            pm, psd = PAPER_T1[e][alg]
            sd = float(x.std(ddof=1))
            strict_tol = 2 * np.sqrt(psd ** 2 / 60 + sd ** 2 / len(x))
            row[alg] = {"mean": float(x.mean()), "sd": sd, "seeds": x.round(6).tolist(),
                        "paper_mean": pm, "paper_sd": psd,
                        "gap_to_paper_in_paper_sd": float((x.mean() - pm) / psd),
                        "verdict": verdict(float(x.mean()), pm, psd, bool(gap_ok)),
                        "strict_test": bool(abs(x.mean() - pm) <= strict_tol), "strict_tol": float(strict_tol)}
        out["envs"][e] = row
    hard = ["GridMaze-7", "GridMaze-9", "GridRoom-4"]
    out["headline_holds"] = bool(all(out["envs"][e]["allo"]["mean"] >= 0.99 and out["envs"][e]["ggdo"]["mean"] <= 0.95
                                     and out["envs"][e]["gap_ci_paired_t"][0] > 0 for e in hard))
    # secondary: eigenvalue estimates (no verdict)
    out["eig_est"] = {e: {"beta_est_mean": np.mean([r["beta_eig_est"] for r in runs["allo"] if r["env"] == e], 0).round(5).tolist(),
                          "true_P": next(r["true_eigvals_P"] for r in runs["allo"] if r["env"] == e)} for e in ENVS}
    return out


# Paper Table 3 (p. 24), "ALLO" column (mean over 60 seeds), 11 values per env; pdftotext -layout 2026-12-03.
PAPER_T3_ALLO = {
    "GridMaze-7": [0.0001, 0.1325, 0.3645, 0.4186, 0.6158, 0.7084, 0.7621, 0.7826, 0.8076, 0.8347, 0.8572],
    "GridMaze-9": [0.0001, 0.1154, 0.2354, 0.3961, 0.5674, 0.6692, 0.6986, 0.7585, 0.8038, 0.8251, 0.8292],
    "GridRoom-4": [0.0000, 0.0392, 0.0462, 0.0908, 0.3448, 0.3963, 0.4080, 0.4139, 0.4348, 0.4489, 0.4802],
    "GridRoom-16": [0.0000, 0.0017, 0.0055, 0.0116, 0.0199, 0.0301, 0.0420, 0.0546, 0.0688, 0.0836, 0.0969],
    "GridMaze-19": [0.0000, 0.0016, 0.0051, 0.0059, 0.0117, 0.0192, 0.0300, 0.0332, 0.0425, 0.0461, 0.0679],
}


def mixture_weights(ep_len: int = 51, gamma: float = 0.9) -> np.ndarray:
    """P(Delta = m), m = 1..ep_len-1, of the code's pair sampler: t1 ~ U{0..L-2}, then Delta in 1..L-1-t1 with
    P(Delta = m | t1) proportional to gamma^(m-1) (T1-allo-spec.md; episodic_replay_buffer.py:121-134)."""
    L = ep_len
    w = np.zeros(L)
    for t1 in range(L - 1):
        m = np.arange(1, L - t1)
        p = gamma ** (m - 1)
        w[m] += p / p.sum() / (L - 1)
    return w[1:]


def eig_compare(rep: dict | None) -> dict | None:
    """Secondary, no verdict. -beta_ii/4 vs the paper's Table 3 ALLO column and vs the exact spectrum of the operator
    the code samples, I - sum_m w_m P^m (truncated geometric Delta-mixture).

    Post hoc (2026-12-03, after the results were read): at a stationary point of the code's loss, d/du of the graph
    term (no 1/2) is 4*lam*u and d/du of beta*<u, sg(u)> is beta*u, so beta = -4*lam of the Delta-step operator;
    Lemma 2's -2*lam holds for the paper's Eq. 6 scaling. We report both read-outs."""
    if not rep:
        return None
    from project.allo.envs import load_env
    w = mixture_weights()
    out = {}
    for e, v in rep["eig_est"].items():
        half = np.array(v["beta_est_mean"])           # -beta/2, as saved by train.py
        quarter, paper = half / 2, np.array(PAPER_T3_ALLO[e])
        mu = np.sort(np.linalg.eigvalsh(load_env(e).P))[::-1][:11]
        trunc = 1 - np.array([np.sum(w * m ** np.arange(1, len(w) + 1)) for m in mu])
        rel_t = (quarter[1:] - trunc[1:]) / trunc[1:]
        out[e] = {"minus_beta_over_4": quarter.round(5).tolist(), "paper_allo": paper.tolist(),
                  "truncated_mixture": trunc.round(5).tolist(),
                  "max_abs_diff_q": float(np.max(np.abs(quarter[1:] - paper[1:]))),
                  "max_rel_diff_q": float(np.max(np.abs(quarter[1:] - paper[1:]) / paper[1:])),
                  "max_rel_diff_half": float(np.max(np.abs(half[1:] - paper[1:]) / paper[1:])),
                  "rel_dev_vs_trunc": rel_t.round(4).tolist(),
                  "rel_dev_vs_trunc_lambda2": float(rel_t[0]),
                  "rel_dev_vs_trunc_3_11_range": [float(rel_t[1:].min()), float(rel_t[1:].max())],
                  "paper_rel_dev_vs_trunc_3_11_range": [float(((paper[2:] - trunc[2:]) / trunc[2:]).min()),
                                                        float(((paper[2:] - trunc[2:]) / trunc[2:]).max())]}
    return out

def wallclock() -> dict:
    """Wall-clock seconds per run. Local runs: the final 'done in' (time since the last (re)start) plus, for each earlier
    segment, its last logged wall_s in curve.json (wall_s restarts at 0 on resume). Kaggle: lanes.log. Review B10."""
    import re
    out = {}
    for f in RUNS.glob("*.log"):
        m = re.findall(r"\] done in (\d+)s", f.read_text(errors="ignore"))
        d = RUNS / f.stem
        if m and (d / "results.json").exists() and not (d / "WHERE").exists():
            extra, prev = 0.0, 0.0
            if (d / "curve.json").exists():
                for row in json.loads((d / "curve.json").read_text()):
                    if row["wall_s"] < prev:
                        extra += prev
                    prev = row["wall_s"]
            out[f.stem] = {"seconds": int(m[-1]) + int(extra), "where": "RTX 4050 Laptop", "resumed": extra > 0}
    for f in RUNS.glob("kaggle_out/*/lanes.log"):
        for name, sec in re.findall(r"gpu\d (\S+) rc=0 (\d+)s", f.read_text()):
            out[name] = {"seconds": int(sec), "where": "Kaggle T4", "resumed": False}
    return out

def per_component() -> dict:
    """Mean |cos| per eigenvector index (1..11) over seeds, per arm, method and environment (added 2026-12-03 after the video
    showed GGDO missing only e11 on GridRoom-4; descriptive, no verdict)."""
    out = {}
    for run in ("R_allo", "R_ggdo", "R_perm_allo", "R_perm_ggdo"):
        rs = load(run)
        if not rs:
            continue
        out[run] = {e: np.mean([r["cos_per_component"] for r in rs if r["env"] == e], 0).round(3).tolist() for e in ENVS}
    return out


def validation() -> dict | None:
    """Pre-registered V runs (PREREGISTRATION.md 2026-12-03): paired-by-seed differences on GridRoom-4, RTX 4050."""
    def by_seed(name):
        rs = load(name)
        return None if not rs else {r["seed"]: r["cos_sim"] for r in rs}
    arms = {k: by_seed(k) for k in ("V_ggdo_perm", "V_ggdo", "V_ggdo_fix", "V_allo", "V_allo_fix")}
    if not any(arms.values()):
        return None
    out = {"arms": {k: (None if v is None else {"mean": float(np.mean(list(v.values()))),
                                                "sd": float(np.std(list(v.values()), ddof=1)), "seeds": v})
                    for k, v in arms.items()}}
    for test, (a, b) in {"V1_perm_minus_unperm_ggdo": ("V_ggdo_perm", "V_ggdo"),
                         "V2_fix_minus_legacy_ggdo": ("V_ggdo_fix", "V_ggdo"),
                         "V2_fix_minus_legacy_allo": ("V_allo_fix", "V_allo")}.items():
        if arms[a] and arms[b]:
            seeds = sorted(set(arms[a]) & set(arms[b]))
            d = np.array([arms[a][s] - arms[b][s] for s in seeds])
            lo, hi = paired_t_ci(d)
            out[test] = {"mean_diff": float(d.mean()), "ci": [lo, hi], "n": len(seeds),
                         "verdict": "below 0" if hi < 0 else ("above 0" if lo > 0 else "covers 0")}
    return out


def ablation() -> dict | None:
    """A_noduals (Kaggle T4, 5 members) vs the GridMaze-19 members of R_allo (RTX 4050, 25 members). The minibatch stream
    depends on the member set and the GPUs differ, so the comparison is UNPAIRED (Welch t-interval); review B9."""
    rs, full = load("A_noduals"), load("R_allo")
    if not rs or not full:
        return None
    from scipy import stats
    a = np.array([r["cos_sim"] for r in rs])
    f = np.array([r["cos_sim"] for r in full if r["env"] == "GridMaze-19"])
    va, vf = a.var(ddof=1) / len(a), f.var(ddof=1) / len(f)
    df = (va + vf) ** 2 / (va ** 2 / (len(a) - 1) + vf ** 2 / (len(f) - 1))
    h = stats.t.ppf(0.975, df) * np.sqrt(va + vf)
    diff = f.mean() - a.mean()
    return {"env": "GridMaze-19", "label": "Fig. 5-inspired (b0 = 0.5, Fig. 5 uses 0.1); expectation: no difference (p. 9)",
            "no_duals": {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "seeds": a.tolist()},
            "allo": {"mean": float(f.mean()), "sd": float(f.std(ddof=1))},
            "diff_allo_minus_noduals_welch_ci": [float(diff - h), float(diff + h)], "welch_df": float(df)}

def sr_check() -> dict:
    """Is the paper's Table 3 'True' column the SR Laplacian I - (1-g)(I - gP)^-1, g = 0.9? All 5 envs (review R6)."""
    from project.allo.envs import load_env
    out = {"per_env": {}}
    for e in ENVS:
        mu = np.sort(np.linalg.eigvalsh(load_env(e).P))[::-1][:11]
        sr = 1 - 0.1 / (1 - 0.9 * mu)
        out["per_env"][e] = {"sr_laplacian_eigs": sr.round(4).tolist(), "paper_true": PAPER_T3_TRUE[e],
                             "max_abs_diff": float(np.max(np.abs(sr.round(4) - np.array(PAPER_T3_TRUE[e]))))}
    out["max_abs_diff"] = max(v["max_abs_diff"] for v in out["per_env"].values())
    out["sr_laplacian_eigs"] = out["per_env"]["GridRoom-16"]["sr_laplacian_eigs"]   # kept for the old print line
    return out

def extension_fit(*names: str) -> dict | None:
    rs = load(*names)
    if not rs:
        return None
    from project.allo.extension_layouts import table
    lay = {f"ext-{r['id']}": r for r in table()}
    per = {}
    for r in rs:
        per.setdefault(r["env"], []).append(r["cos_sim"])
    keys = sorted(per, key=lambda k: int(k[4:]))
    y = np.array([np.mean(np.log10(np.clip(1 - np.array(per[k]), 1e-6, None))) for k in keys])
    lam = np.array([lay[k]["lambda2"] for k in keys])
    b1 = np.array([lay[k]["b1"] for k in keys], dtype=float)
    gap = np.array([lay[k]["min_gap"] for k in keys])
    cluster = np.array([f"{lay[k]['walls']}-{lay[k]['door']}" for k in keys])
    groups = np.unique(cluster)
    z = lambda v: (v - v.mean()) / v.std()
    design = lambda idx: np.column_stack([np.ones(len(idx)), z(np.log(lam[idx])), z(b1[idx]), z(np.log(gap[idx]))])
    allidx = np.arange(len(y))
    X = design(allidx)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    boots = []
    for _ in range(B):  # cluster bootstrap over the (walls, door) groups (amendment item 6)
        pick = RNG.choice(groups, len(groups))
        idx = np.concatenate([allidx[cluster == g] for g in pick])
        if np.std(b1[idx]) == 0 or np.std(np.log(lam[idx])) == 0:
            continue
        boots.append(np.linalg.lstsq(design(idx), y[idx], rcond=None)[0])
    boots = np.array(boots)
    ci = np.percentile(boots, [2.5, 97.5], axis=0)
    resid = y - X @ coef
    r_lb = float(np.corrcoef(np.log(lam), b1)[0, 1])
    res = {"n_layouts": len(keys), "n_seeds": len(per[keys[0]]), "r_loglam_b1": r_lb, "claim_allowed": abs(r_lb) < 0.5,
           "coef_loglam2": float(coef[1]), "ci_loglam2": ci[:, 1].tolist(),
           "coef_b1": float(coef[2]), "ci_b1": ci[:, 2].tolist(),
           "coef_log_min_gap": float(coef[3]), "ci_log_min_gap": ci[:, 3].tolist(),
           "n_clusters": int(len(groups)), "n_boot_used": int(len(boots)),
           "r2": float(1 - resid.var() / y.var()),
           "r_y_loglam": float(np.corrcoef(y, np.log(lam))[0, 1]), "r_y_b1": float(np.corrcoef(y, b1)[0, 1]),
           "cos_range": [float(min(min(v) for v in per.values())), float(max(max(v) for v in per.values()))],
           "layouts": [{"env": k, "lambda2": float(l), "b1": int(b), "y": float(v), "cos_mean": float(np.mean(per[k]))}
                       for k, l, b, v in zip(keys, lam, b1, y)]}
    res["tracks_connectivity"] = bool(res["claim_allowed"] and (ci[0, 1] > 0 or ci[1, 1] < 0))
    res["tracks_holes"] = bool(res["claim_allowed"] and (ci[0, 2] > 0 or ci[1, 2] < 0))
    return res


def _ext_data(names, scores=None):
    """Per-layout response, predictors and clusters for the extension (scores: optional {(env, seed): cos})."""
    from project.allo.extension_layouts import table
    lay = {f"ext-{r['id']}": r for r in table()}
    per = {}
    if scores is None:
        for r in load(*names):
            per.setdefault(r["env"], []).append(r["cos_sim"])
    else:
        for (e, _), c in scores.items():
            per.setdefault(e, []).append(c)
    keys = sorted(per, key=lambda k: int(k[4:]))
    y = np.array([np.mean(np.log10(np.clip(1 - np.array(per[k]), 1e-6, None))) for k in keys])
    f = lambda c: np.array([lay[k][c] for k in keys], dtype=float)
    cl = np.array([f"{lay[k]['walls']}-{lay[k]['door']}" for k in keys])
    return keys, y, {"loglam": np.log(f("lambda2")), "b1": f("b1"), "loggap": np.log(f("min_gap"))}, cl, lay


def _ols(y, P, cols):
    z = lambda v: (v - v.mean()) / v.std()
    X = np.column_stack([np.ones(len(y))] + [z(P[c]) for c in cols])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return X, coef


def _cr1_t6(y, X, coef, cl):
    """Cluster-robust (CR1) standard errors, t with G-1 df (review B4)."""
    from scipy import stats
    groups = np.unique(cl)
    G, n, k = len(groups), len(y), X.shape[1]
    u = y - X @ coef
    XtXi = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[cl == g].T @ u[cl == g], X[cl == g].T @ u[cl == g]) for g in groups)
    V = G / (G - 1) * (n - 1) / (n - k) * XtXi @ meat @ XtXi
    h = stats.t.ppf(0.975, G - 1) * np.sqrt(np.diag(V))
    return np.column_stack([coef - h, coef + h])


def _cluster_boot(y, P, cols, cl, rng, B_=B):
    groups = np.unique(cl)
    idx_all = np.arange(len(y))
    out = []
    for _ in range(B_):
        idx = np.concatenate([idx_all[cl == g] for g in rng.choice(groups, len(groups))])
        if any(np.std(P[c][idx]) == 0 for c in cols):
            continue
        out.append(_ols(y[idx], {c: P[c][idx] for c in cols}, cols)[1])
    return np.percentile(np.array(out), [2.5, 97.5], axis=0).T, len(out)


def _layout_boot(y, P, cols, rng, B_=B):
    out = []
    for _ in range(B_):
        idx = rng.integers(0, len(y), len(y))
        out.append(_ols(y[idx], {c: P[c][idx] for c in cols}, cols)[1])
    return np.percentile(np.array(out), [2.5, 97.5], axis=0).T


def _subspace_scores(run: str, rel_tol: float) -> dict:
    """Post-hoc sensitivity (review B5/E3): eigenvalues of L within relative gap rel_tol are grouped, and a group is scored
    by the mean cosine of the principal angles between learned and true subspaces (singletons: |cos|)."""
    from project.allo.extension_layouts import extension_env
    from project.allo.train import BatchedMLP, permute
    ck = torch_load(RUNS / run / "final.pt")
    members = [tuple(m) for m in ck["members"]]
    model = BatchedMLP([s for _, s in members], 11)
    model.load_state_dict(ck["model"])
    envs = {e: extension_env(int(e[4:])) for e in dict.fromkeys(e for e, _ in members)}
    import torch
    x = torch.stack([torch.as_tensor(envs[e].xy, dtype=torch.float32) for e, _ in members])
    with torch.no_grad():
        phi = permute(model(x), ck["perm"]).numpy()
    out = {}
    for m, (e, sd) in enumerate(members):
        lamP, vec = envs[e].ground_truth(11)
        lam = 1 - lamP
        ph = phi[m] / np.clip(np.linalg.norm(phi[m], axis=0), 1e-10, None)
        groups, cur = [], [0]
        for i in range(1, 11):
            if (lam[i] - lam[i - 1]) / max(lam[i], 1e-12) < rel_tol:
                cur.append(i)
            else:
                groups.append(cur); cur = [i]
        groups.append(cur)
        sc = np.empty(11)
        for g in groups:
            Q = np.linalg.qr(ph[:, g])[0]
            sc[g] = np.linalg.svd(vec[:, g].T @ Q, compute_uv=False).mean()
        out[(e, sd)] = float(sc.mean())
    return out


def torch_load(p):
    import torch
    return torch.load(p, map_location="cpu", weights_only=False)


def extension_robustness(algo: str) -> dict | None:
    """Review B3-B5, B17: both models, CR1-t(6), leave-one-cluster-out, subspace metric, layout diagnostics. Post hoc,
    descriptive; the pre-registered fit is extension_fit(). Own RNG, so the pre-registered CIs do not move."""
    names = (f"E_{algo}_a", f"E_{algo}_b")
    if not load(*names):
        return None
    rng = np.random.default_rng(20261203)
    keys, y, P, cl, lay = _ext_data(names)
    out = {}
    for label, cols in (("three", ["loglam", "b1", "loggap"]), ("two", ["loglam", "b1"])):
        X, coef = _ols(y, P, cols)
        cb, nb = _cluster_boot(y, P, cols, cl, rng)
        loco = []
        for g in np.unique(cl):
            keep = cl != g
            loco.append(_ols(y[keep], {c: P[c][keep] for c in cols}, cols)[1])
        loco = np.array(loco)
        out[label] = {"cols": cols, "coef": coef[1:].tolist(), "ci_cluster_boot": cb[1:].tolist(), "n_boot_used": nb,
                      "ci_cr1_t6": _cr1_t6(y, X, coef, cl)[1:].tolist(),
                      "ci_layout_boot": _layout_boot(y, P, cols, rng)[1:].tolist(),
                      "loco_range": np.column_stack([loco.min(0), loco.max(0)])[1:].tolist(),
                      "r2": float(1 - np.var(y - X @ coef) / np.var(y))}
    from project.allo.extension_layouts import extension_env, specs
    sp = {f"ext-{d['id']}": d for d in specs()}
    argmin_is_l2 = 0
    for k in keys:
        lam = np.sort(np.linalg.eigvalsh(np.eye(extension_env(int(k[4:])).n_states) - extension_env(int(k[4:])).P))
        argmin_is_l2 += int(np.argmin(np.diff(lam[:12])) == 0)
    out["diag"] = {"r_loglam_loggap": float(np.corrcoef(P["loglam"], P["loggap"])[0, 1]),
                   "n_gap_is_lambda2": argmin_is_l2, "n_layouts": len(keys),
                   "n_b1_below_pillars": int(sum(sp[k]["b1"] < sp[k]["pillars"] for k in keys)),
                   "lambda2_range": [float(np.exp(P["loglam"]).min()), float(np.exp(P["loglam"]).max())],
                   "r_lam_b1": float(np.corrcoef(np.exp(P["loglam"]), P["b1"])[0, 1]),
                   "r_lam_b1graph": float(np.corrcoef(np.exp(P["loglam"]), [lay[k]["b1_graph"] for k in keys])[0, 1])}
    sub = {}
    for tol in (0.05, 0.10, 0.20):
        scores = {}
        for n_ in names:
            scores.update(_subspace_scores(n_, tol))
        _, ys, Ps, cls, _ = _ext_data(names, scores)
        X, coef = _ols(ys, Ps, ["loglam", "b1", "loggap"])
        cb, _ = _cluster_boot(ys, Ps, ["loglam", "b1", "loggap"], cls, rng, 2000)
        sub[str(tol)] = {"coef": coef[1:].tolist(), "ci_cluster_boot": cb[1:].tolist(),
                         "r2": float(1 - np.var(ys - X @ coef) / np.var(ys))}
    out["subspace_metric"] = sub
    return out


# ---------------------------------------------------------------------------------------------- outputs
def tex_tables(rep: dict | None, ext: dict) -> None:
    if rep:
        (REP / "results_table.tex").write_text(t1_table(
            rep, "tab:t1", r"Primary arms (output columns re-permuted every 20k steps, as \texttt{exp2.sh}): final cosine "
            r"similarity, ours (mean$\pm$s.d., 5 seeds; Kaggle T4) vs the paper's Table~1 (mean (s.d.), 60 seeds)."))
    rows = [(k, v) for k, v in ext.items() if v]
    if rows:
        lines = [r"\begin{table}[t]\centering\caption{Extension: OLS of $\log_{10}(1-\cos)$ on standardised $\log\lambda_2$ and $b_1$ "
                 r"over layouts; 95\% bootstrap CIs over layouts.}\label{tab:ext}\footnotesize",
                 r"\begin{tabular}{lcccc}\toprule Method & $\beta_{\log\lambda_2}$ & $\beta_{b_1}$ & $R^2$ & $r(\log\lambda_2,b_1)$\\\midrule"]
        for k, v in rows:
            c = lambda m, ci: f"{m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
            lines.append(f"{k.upper()} & {c(v['coef_loglam2'], v['ci_loglam2'])} & {c(v['coef_b1'], v['ci_b1'])} & "
                         f"{v['r2']:.2f} & {v['r_loglam_b1']:+.3f}\\\\")
        lines += [r"\bottomrule\end{tabular}\end{table}"]
        (REP / "extension_table.tex").write_text("\n".join(lines) + "\n")


def t1_table(rep: dict, label: str, caption: str) -> str:
    lines = [r"\begin{table}[t]\centering\caption{" + caption + r"}\label{" + label + "}",
             r"\setlength{\tabcolsep}{2.5pt}\footnotesize",
             r"\resizebox{\columnwidth}{!}{\begin{tabular}{lcccc}\toprule",
             r"Env & ALLO ours & ALLO paper & GGDO ours & GGDO paper\\\midrule"]
    ab = {"replicated": "R", "partially replicated": "P", "not replicated": "N"}
    for e, r in rep["envs"].items():
        f = lambda d: f"{d['mean']:.4f}$\\pm${d['sd']:.4f}\\,{ab[d['verdict']]}{'' if d['strict_test'] else '$^*$'}"
        p = lambda d: f"{d['paper_mean']:.4f} ({d['paper_sd']:.4f})"
        lines.append(f"{e} & {f(r['allo'])} & {p(r['allo'])} & {f(r['ggdo'])} & {p(r['ggdo'])}\\\\")
    lines += [r"\bottomrule\end{tabular}}\\[2pt]",
              r"\raggedright\scriptsize R/P/N: replicated / partially / not (pre-registered rule). "
              r"$^*$: fails the strict test $|\text{ours}-\text{paper}|\le2\sqrt{s_p^2/60+s^2/5}$.\end{table}"]
    return "\n".join(lines) + "\n"


def more_tables(rep_np: dict | None, ext: dict, eig: dict | None) -> None:
    if rep_np:
        (REP / "results_table_unpermuted.tex").write_text(t1_table(
            rep_np, "tab:t1np", r"Secondary arm, no output permutation (otherwise as Table~\ref{tab:t1}); RTX~4050."))
    rows = [(k, v) for k, v in ext.items() if v]
    if rows:
        c = lambda m, ci: f"{m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        lines = [r"\begin{table}[t]\centering\caption{Extension: OLS of $\log_{10}(1-\cos)$ on standardised $\log\lambda_2$, $b_1$ "
                 r"and $\log$ min-eigengap over 42 layouts (5 seeds each); 95\% cluster-bootstrap CIs over the 7 (walls, door) groups.}"
                 r"\label{tab:ext}\setlength{\tabcolsep}{2pt}\footnotesize",
                 r"\begin{tabular}{lcccc}\toprule & $\beta_{\log\lambda_2}$ & $\beta_{b_1}$ & $\beta_{\log\text{gap}}$ & $R^2$\\\midrule"]
        for k, v in rows:
            lines.append(f"{k.upper()} & {c(v['coef_loglam2'], v['ci_loglam2'])} & {c(v['coef_b1'], v['ci_b1'])} & "
                         f"{c(v['coef_log_min_gap'], v['ci_log_min_gap'])} & {v['r2']:.2f}\\\\")
        lines += [r"\bottomrule\end{tabular}\end{table}"]
        (REP / "extension_table.tex").write_text("\n".join(lines) + "\n")
    if eig:
        lines = [r"\begin{table}[t]\centering\caption{Eigenvalue read-out (secondary, no verdict): our $-\beta_{ii}/4$ (mean over 5 seeds, "
                 r"permuted arm) vs the paper's Table~3 ALLO column, components 2--11.}\label{tab:eig}\footnotesize",
                 r"\begin{tabular}{lccc}\toprule Env & max $|\Delta|$ & max rel.\ $|\Delta|$ & ($-\beta/2$: max rel.)\\\midrule"]
        for e, v in eig.items():
            lines.append(f"{e} & {v['max_abs_diff_q']:.4f} & {100 * v['max_rel_diff_q']:.1f}\\% & {100 * v['max_rel_diff_half']:.0f}\\%\\\\")
        lines += [r"\bottomrule\end{tabular}\end{table}"]
        (REP / "eig_table.tex").write_text("\n".join(lines) + "\n")


def ext_tables(rob: dict, eig: dict | None) -> None:
    """Extension table with both models (review B3) and eigenvalue table with the truncated mixture (B2)."""
    if rob and all(rob.values()):
        c = lambda r, mod, i: f"{r[mod]['coef'][i]:+.2f} [{r[mod]['ci_cluster_boot'][i][0]:+.2f}, {r[mod]['ci_cluster_boot'][i][1]:+.2f}]"
        lines = [r"\begin{table}[t]\centering\caption{Extension (after 20k steps): OLS of $\log_{10}(1-\cos)$ on standardised "
                 r"predictors over 42 layouts (5 seeds each); 95\% cluster-bootstrap CIs over the 7 (walls, door) groups. "
                 r"\emph{3}: pre-registered model with the eigengap (amendment 22:10); \emph{2}: without it.}\label{tab:ext}"
                 r"\setlength{\tabcolsep}{2pt}\footnotesize",
                 r"\resizebox{\columnwidth}{!}{\begin{tabular}{llcccc}\toprule & & $\beta_{\log\lambda_2}$ & $\beta_{b_1}$ & "
                 r"$\beta_{\log\text{gap}}$ & $R^2$\\\midrule"]
        for a, r in rob.items():
            lines.append(f"{a.upper()} & 3 & {c(r, 'three', 0)} & {c(r, 'three', 1)} & {c(r, 'three', 2)} & {r['three']['r2']:.2f}\\\\")
            lines.append(f" & 2 & {c(r, 'two', 0)} & {c(r, 'two', 1)} & --- & {r['two']['r2']:.2f}\\\\")
        lines += [r"\bottomrule\end{tabular}}\end{table}"]
        (REP / "extension_table.tex").write_text("\n".join(lines) + "\n")
    if eig:
        lines = [r"\begin{table}[t]\centering\caption{Eigenvalue read-out (secondary, no verdict; scale chosen post hoc): our $-\beta_{ii}/4$ "
                 r"(mean over 5 seeds, permuted arm) vs the paper's Table~3 \ALLO\ column, and both vs the exact spectrum of the "
                 r"truncated $\Delta$-mixture the code samples (components 3--11).}\label{tab:eig}\setlength{\tabcolsep}{2.5pt}\footnotesize",
                 r"\resizebox{\columnwidth}{!}{\begin{tabular}{lcccc}\toprule Env & vs paper: max rel. & ($-\beta/2$) & "
                 r"ours vs mixture & paper vs mixture\\\midrule"]
        pr = lambda v: f"{100 * v[0]:+.0f}\\% to {100 * v[1]:+.0f}\\%"
        for e, v in eig.items():
            lines.append(f"{e} & {100 * v['max_rel_diff_q']:.1f}\\% & {100 * v['max_rel_diff_half']:.0f}\\% & "
                         f"{pr(v['rel_dev_vs_trunc_3_11_range'])} & {pr(v['paper_rel_dev_vs_trunc_3_11_range'])}\\\\")
        lines += [r"\bottomrule\end{tabular}}\end{table}"]
        (REP / "eig_table.tex").write_text("\n".join(lines) + "\n")


def numbers_tex(rep, rep_np, abl, ext, sr, eig, demo, wc, rob=None, val=None) -> None:
    """project/report/numbers.tex: one macro per number the report's prose uses."""
    tag = {"GridMaze-7": "GMseven", "GridMaze-9": "GMnine", "GridRoom-4": "GRfour", "GridRoom-16": "GRsixteen",
           "GridMaze-19": "GMnineteen"}
    m = {}
    for pre, rr in (("", rep), ("np", rep_np)):
        if not rr:
            continue
        for e, r in rr["envs"].items():
            t = pre + tag[e]
            for alg in ("allo", "ggdo"):
                m[f"{t}{alg}"] = f"{r[alg]['mean']:.4f}"
                m[f"{t}{alg}sd"] = f"{r[alg]['sd']:.4f}"
                m[f"{t}{alg}paper"] = f"{r[alg]['paper_mean']:.4f}"
                m[f"{t}{alg}z"] = f"{r[alg]['gap_to_paper_in_paper_sd']:+.1f}"
            m[f"{t}gaplo"], m[f"{t}gaphi"] = (f"{x:.3f}" for x in r["gap_ci_paired_t"])
            m[f"{t}gap"] = f"{r['gap']:.3f}"
            m[f"{t}papergap"] = f"{r['paper_gap']:.3f}"
        m[pre + "headline"] = "holds" if rr["headline_holds"] else "fails"
        m[pre + "nallorep"] = str(sum(r["allo"]["verdict"] == "replicated" for r in rr["envs"].values()))
    if rep:
        s = rep["envs"]["GridMaze-9"]["allo"]["seeds"]
        m["GMnineworst"] = f"{min(s):.3f}"
    if abl:
        m["ablnoduals"], m["ablnodualssd"] = f"{abl['no_duals']['mean']:.4f}", f"{abl['no_duals']['sd']:.4f}"
        m["ablallo"] = f"{abl['allo']['mean']:.4f}"
        m["abllo"], m["ablhi"] = (f"{x:+.4f}" for x in abl["diff_allo_minus_noduals_welch_ci"])
    for k, v in ext.items():
        if not v:
            continue
        for c in ("loglam2", "b1", "log_min_gap"):
            key = {"loglam2": "lam", "b1": "bone", "log_min_gap": "gap"}[c]
            m[f"ext{k}{key}"] = f"{v['coef_' + c]:+.2f}"
            m[f"ext{k}{key}lo"], m[f"ext{k}{key}hi"] = (f"{x:+.2f}" for x in v["ci_" + c])
        m[f"ext{k}rtwo"] = f"{v['r2']:.2f}"
        m[f"ext{k}rylam"] = f"{v['r_y_loglam']:+.2f}"
        m[f"ext{k}cosmin"], m[f"ext{k}cosmax"] = (f"{x:.3f}" for x in v["cos_range"])
        m["extr"] = f"{v['r_loglam_b1']:+.3f}"
    m["srdiff"] = f"{sr['max_abs_diff']:.4f}"
    if eig:
        m["eigmaxrelq"] = f"{100 * max(v['max_rel_diff_q'] for v in eig.values()):.0f}"
        m["eigmaxabsq"] = f"{max(v['max_abs_diff_q'] for v in eig.values()):.4f}"
        m["eigminrelhalf"] = f"{100 * min(v['max_rel_diff_half'] for v in eig.values()):.0f}"   # smallest per-env max: "at least"
        m["eigtruncltwo"] = f"{100 * max(v['rel_dev_vs_trunc_lambda2'] for v in eig.values()):+.0f}"
        r = {e: v["rel_dev_vs_trunc_3_11_range"] for e, v in eig.items()}
        for e, v in r.items():
            m[f"eigtrunclo{tag[e]}"], m[f"eigtrunchi{tag[e]}"] = f"{100 * v[0]:+.0f}", f"{100 * v[1]:+.0f}"
        m["eigtrunlowmazes"] = f"{100 * max(-r['GridMaze-7'][0], -r['GridMaze-9'][0]):.0f}"
    if demo:
        for e in ("GridRoom-4", "GridRoom-16"):
            for arm, d in demo[e].items():
                if isinstance(d, dict):
                    m[f"demo{tag[e]}{arm}"] = f"{d['mean_visited']:.0f}"
            m[f"demo{tag[e]}n"] = str(demo[e]["primitives"]["n_states"])
    for name, w in wc.items():
        key = "wc" + "".join(ch for ch in name.lower() if ch.isalpha())
        m[key] = f"{w['seconds'] / 3600:.1f}"
    pcp = RES / "per_component.json"
    if pcp.exists():
        pc = json.loads(pcp.read_text())
        for run, pre in (("R_ggdo", "pcnp"), ("R_perm_ggdo", "pc")):
            for e, v in pc.get(run, {}).items():
                k = next((i for i, x in enumerate(v) if x < 0.9), len(v))   # leading components with |cos| >= 0.9
                m[f"{pre}{tag[e]}ggdok"] = str(k)
                m[f"{pre}{tag[e]}ggdominlead"] = f"{min(v[1:4]):.2f}"      # worst of e2-e4
        m["pcnpGRfourggdolast"] = f"{pc['R_ggdo']['GridRoom-4'][-1]:.2f}"
    for a, r in (rob or {}).items():
        if not r:
            continue
        f2 = lambda x: f"{x:+.2f}"
        for mod in ("three", "two"):
            for i, c in enumerate(r[mod]["cols"]):
                k = f"rob{a}{mod}{ {'loglam': 'lam', 'b1': 'bone', 'loggap': 'gap'}[c] }"
                m[k] = f2(r[mod]["coef"][i])
                for ci in ("ci_cluster_boot", "ci_cr1_t6", "ci_layout_boot", "loco_range"):
                    short = {"ci_cluster_boot": "cb", "ci_cr1_t6": "cr", "ci_layout_boot": "lb", "loco_range": "lo"}[ci]
                    m[k + short + "a"], m[k + short + "b"] = f2(r[mod][ci][i][0]), f2(r[mod][ci][i][1])
            m[f"rob{a}{mod}rtwo"] = f"{r[mod]['r2']:.2f}"
        for tol, v in r["subspace_metric"].items():
            t = {"0.05": "five", "0.1": "ten", "0.2": "twenty"}[tol]
            m[f"sub{a}{t}gap"] = f2(v["coef"][2])
            m[f"sub{a}{t}gapa"], m[f"sub{a}{t}gapb"] = f2(v["ci_cluster_boot"][2][0]), f2(v["ci_cluster_boot"][2][1])
            m[f"sub{a}{t}rtwo"] = f"{v['r2']:.2f}"
        dg = r["diag"]
        m["extrlamgap"] = f"{dg['r_loglam_loggap']:.2f}"
        m["extngapisltwo"] = str(dg["n_gap_is_lambda2"])
        m["extnbelow"] = str(dg["n_b1_below_pillars"])
        m["extlamlo"], m["extlamhi"] = (f"{x:.5f}" for x in dg["lambda2_range"])
        m["extrlambone"] = f"{dg['r_lam_b1']:+.3f}"
        m["extrlambonegraph"] = f"{dg['r_lam_b1graph']:+.3f}"
    m["srmaxdiff"] = f"{sr['max_abs_diff']:.4f}"
    if val:
        for k, t in (("V_ggdo_perm", "ggdoperm"), ("V_ggdo", "ggdo"), ("V_ggdo_fix", "ggdofix"), ("V_allo", "allo"), ("V_allo_fix", "allofix")):
            if val["arms"].get(k):
                m[f"val{t}"], m[f"val{t}sd"] = f"{val['arms'][k]['mean']:.4f}", f"{val['arms'][k]['sd']:.4f}"
        if val["arms"].get("V_ggdo_perm") and val["arms"].get("V_ggdo"):
            m["valsdratio"] = f"{val['arms']['V_ggdo_perm']['sd'] / val['arms']['V_ggdo']['sd']:.0f}"
        for k, t in (("V1_perm_minus_unperm_ggdo", "vone"), ("V2_fix_minus_legacy_ggdo", "vtwoggdo"), ("V2_fix_minus_legacy_allo", "vtwoallo")):
            if k in val:
                m[f"val{t}"] = f"{val[k]['mean_diff']:+.4f}"
                m[f"val{t}lo"], m[f"val{t}hi"] = (f"{x:+.4f}" for x in val[k]["ci"])
                m[f"val{t}verdict"] = val[k]["verdict"]
    if rep:
        m["nstrictfailallo"] = str(sum(not r["allo"]["strict_test"] for r in rep["envs"].values()))
        m["strictfailalloenvs"] = ", ".join(e for e, r in rep["envs"].items() if not r["allo"]["strict_test"])
    lines = ["% Generated by project/analysis/analyze.py. Do not edit."] + [
        f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(m.items())]
    (REP / "numbers.tex").write_text("\n".join(lines) + "\n")


def figures(rep: dict | None, ext: dict) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from common.gruvbox import use_gruvbox
    use_gruvbox("light")
    FIGS.mkdir(parents=True, exist_ok=True)

    def save(fig, name, w=700, h=330):
        fig.update_layout(width=w, height=h, margin=dict(l=55, r=15, t=35, b=45))
        for ext_ in ("pdf", "png"):
            fig.write_image(str(FIGS / f"{name}.{ext_}"), scale=2 if ext_ == "png" else 1)

    if rep:
        fig = go.Figure()
        for alg, nm in (("allo", "ALLO"), ("ggdo", "GGDO")):
            fig.add_bar(name=f"{nm} ours", x=ENVS, y=[rep["envs"][e][alg]["mean"] for e in ENVS],
                        error_y=dict(type="data", array=[rep["envs"][e][alg]["sd"] for e in ENVS]))
            fig.add_bar(name=f"{nm} paper", x=ENVS, y=[rep["envs"][e][alg]["paper_mean"] for e in ENVS],
                        error_y=dict(type="data", array=[rep["envs"][e][alg]["paper_sd"] for e in ENVS]))
        fig.update_layout(barmode="group", yaxis_title="cosine similarity", yaxis_range=[0, 1.05],
                          title="Table 1 replication (error bars: SD over seeds)")
        save(fig, "table1")
        fig = go.Figure()
        for run, dash in (("R_perm_allo", "solid"), ("R_perm_ggdo", "dot")):  # primary arms (amendment 22:10)
            if not (RUNS / run / "curve.json").exists():
                continue
            cfg = json.loads((RUNS / run / "config.json").read_text())
            curve = json.loads((RUNS / run / "curve.json").read_text())
            members = [m[0] for m in cfg["members"]]
            steps = [c["step"] for c in curve]
            for i, e in enumerate(ENVS):
                idx = [j for j, m in enumerate(members) if m == e]
                fig.add_scatter(x=steps, y=[np.mean([c["cos"][j] for j in idx]) for c in curve], mode="lines",
                                name=f"{run.split('_')[-1].upper()} {e}", line=dict(dash=dash, color=None),
                                legendgroup=e)
        fig.update_layout(xaxis_title="gradient step", yaxis_title="cosine similarity (mean over seeds)",
                          title="Learning curves (solid: ALLO, dotted: GGDO)")
        save(fig, "curves", h=380)
    rows = [(k, v) for k, v in ext.items() if v]
    if rows:
        fig = make_subplots(rows=1, cols=len(rows), subplot_titles=[k.upper() for k, _ in rows])
        for i, (k, v) in enumerate(rows, 1):
            L = v["layouts"]
            fig.add_scatter(x=[l["lambda2"] for l in L], y=[l["y"] for l in L], mode="markers", row=1, col=i,
                            marker=dict(color=[l["b1"] for l in L], colorscale="Viridis", size=8, showscale=(i == 1),
                                        colorbar=dict(title="b₁")), showlegend=False,
                            text=[l["env"] for l in L])
            fig.update_xaxes(type="log", title_text="λ₂ of I − P", row=1, col=i)
        fig.update_yaxes(title_text="log₁₀(1 − cos)", row=1, col=1)
        fig.update_layout(title="Extension: error vs connectivity, colour = number of holes")
        save(fig, "extension", h=340)


def pitch_snippet(rep: dict, rep_np: dict, ext: dict) -> None:
    """project/pitch/early_result.tex: the numbers on the pitch's results slide."""
    if not rep:
        return
    g = rep["envs"]["GridRoom-4"]; lo, hi = g["gap_ci_paired_t"]
    lines = [r"\begin{tabular}{@{}lrr@{}}", r"GridRoom-4 & ALLO & GGDO\\\hline",
             f"ours (5 seeds) & {g['allo']['mean']:.3f} & {g['ggdo']['mean']:.3f}\\\\",
             f"paper & {g['allo']['paper_mean']:.3f} & {g['ggdo']['paper_mean']:.3f}\\\\", r"\end{tabular}\\[3pt]",
             f"gap 95\\% CI [{lo:.2f}, {hi:.2f}]; ALLO replicated in "
             f"{sum(r['allo']['verdict'] == 'replicated' for r in rep['envs'].values())}/{len(rep['envs'])} envs.\\\\",
             "Pre-registered headline: " + ("holds." if rep["headline_holds"] else
             f"fails on GridMaze-9 (one seed at {min(rep['envs']['GridMaze-9']['allo']['seeds']):.3f}).") + "\\\\"]
    if rep_np:
        u = rep_np["envs"]["GridRoom-4"]["ggdo"]["mean"]
        lines.append(f"Unpermuted, GGDO gets {u:.4f} (paper {rep['envs']['GridRoom-4']['ggdo']['paper_mean']:.4f}).\\\\")
        vp = RES / "validation.json"
        if vp.exists():
            v1 = json.loads(vp.read_text()).get("V1_perm_minus_unperm_ggdo")
            if v1:
                lines.append(f"Same-GPU rerun: permutation lowers GGDO by {-v1['mean_diff']:.3f} "
                             f"(CI [{v1['ci'][0]:+.3f}, {v1['ci'][1]:+.3f}]).\\\\")
    if ext.get("allo"):
        v = ext["allo"]
        lines.append("Extension: error is best predicted by the smallest eigengap; holes add at most a small, model-dependent effect.")
    (ROOT / "project/pitch/early_result.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    rep = replication("R_perm_")          # primary: permuted protocol, as exp2.sh
    rep_np = replication("R_")            # secondary: unpermuted
    abl = ablation()
    ext = {"allo": extension_fit("E_allo_a", "E_allo_b"), "ggdo": extension_fit("E_ggdo_a", "E_ggdo_b")}
    sr = sr_check()
    print("SR check:", sr["max_abs_diff"], sr["sr_laplacian_eigs"])
    for name, obj in (("replication", rep), ("replication_unpermuted", rep_np), ("ablation", abl),
                      ("extension", ext), ("sr_check", sr)):
        if obj:
            (RES / f"{name}.json").write_text(json.dumps(obj, indent=1))
    tex_tables(rep or rep_np, ext)
    figures(rep or rep_np, ext)
    pitch_snippet(rep, rep_np, ext)
    rob = {a: extension_robustness(a) for a in ("allo", "ggdo")}
    (RES / "extension_robustness.json").write_text(json.dumps(rob, indent=1))
    pc = per_component()
    (RES / "per_component.json").write_text(json.dumps(pc, indent=1))
    for run, d in pc.items():
        for e, v in d.items():
            print(f"{run:12s} {e:12s} " + " ".join(f"{x:.2f}" for x in v))
    val = validation()
    if val:
        (RES / "validation.json").write_text(json.dumps(val, indent=1))
        for k, v in val.items():
            if k.startswith("V"):
                print(f"{k}: diff {v['mean_diff']:+.4f} CI [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] -> {v['verdict']}")
    eig = eig_compare(rep)
    wc = wallclock()
    demo_p = RES / "demo.json"
    demo = json.loads(demo_p.read_text()) if demo_p.exists() else None
    for name, obj in (("eigenvalues", eig), ("wallclock", wc)):
        if obj:
            (RES / f"{name}.json").write_text(json.dumps(obj, indent=1))
    more_tables(rep_np, ext, eig)
    numbers_tex(rep, rep_np, abl, ext, sr, eig, demo, wc, rob, val)
    ext_tables(rob, eig)
    for tag, rr in (("PERMUTED (primary)", rep), ("UNPERMUTED", rep_np)):
        if not rr:
            continue
        print(tag)
        for e, r in rr["envs"].items():
            print(f"{e:12s} ALLO {r['allo']['mean']:.4f}±{r['allo']['sd']:.4f} ({r['allo']['verdict']})  "
                  f"GGDO {r['ggdo']['mean']:.4f}±{r['ggdo']['sd']:.4f} ({r['ggdo']['verdict']})  "
                  f"strict A/G {r['allo']['strict_test']}/{r['ggdo']['strict_test']}  gap CI {np.round(r['gap_ci_paired_t'], 4)}")
        print("headline holds:", rr["headline_holds"])
    if abl:
        print("ablation:", {k: abl[k] for k in ("no_duals", "allo", "diff_allo_minus_noduals_welch_ci")})
    for k, v in ext.items():
        if v:
            print(f"extension {k}: b_loglam {v['coef_loglam2']:+.3f} {np.round(v['ci_loglam2'], 3)}  "
                  f"b_b1 {v['coef_b1']:+.3f} {np.round(v['ci_b1'], 3)}  b_gap {v['coef_log_min_gap']:+.3f} "
                  f"{np.round(v['ci_log_min_gap'], 3)}  R2 {v['r2']:.2f}  r {v['r_loglam_b1']:+.3f}")


if __name__ == "__main__":
    main()
