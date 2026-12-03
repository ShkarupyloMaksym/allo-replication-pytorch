"""Demo video for the defense (syllabus: "video or live demo of the agent") -> project/demo/allo_demo.mp4.

Scenes: title; the task (GridRoom-4 and its true eigenvectors); learning (ALLO vs GGDO snapshots, from runs/video_{allo,ggdo}
trained with --snapshot-every); the agent (random walk vs eigenoptions from the R_perm_allo seed-2607 checkpoint in
GridRoom-16); summary (numbers read from project/results/*.json). Every number on screen is computed here or read from those
files.

    uv run python -m project.allo.train --name video_allo --algo allo --envs GridRoom-4 --seeds 2607 --steps 40000 \
        --snapshot-every 200 --device cpu          # and the same with --algo ggdo --name video_ggdo
    uv run python -m project.demo.video
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from project.allo.envs import GridEnv, load_env
from project.allo.metric import cosine_similarity
from project.demo.eigenoptions import explore, learned_vectors, option_policies, COMPONENTS

ROOT = Path(__file__).resolve().parents[2]
W, H, FPS = 1280, 720, 30
BG, INK, MUTED, WALL = (251, 241, 199), (60, 56, 54), (124, 111, 100), (60, 56, 54)
NEG, POS, ACC = (69, 133, 136), (214, 93, 14), (152, 151, 26)
OPT_COL = [(214, 93, 14), (69, 133, 136), (152, 151, 26), (177, 98, 134)]
FONT_DIR = Path("/usr/share/fonts/noto")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf")), size)


F_TITLE, F_H, F_TXT, F_SMALL = font(54, True), font(30, True), font(22), font(17)


class Writer:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                   "-crf", "20", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self.n = 0

    def add(self, im: Image.Image, times: int = 1) -> None:
        b = im.convert("RGB").tobytes()
        for _ in range(times):
            self.p.stdin.write(b)
            self.n += 1

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()


def canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (W, H), BG)
    return im, ImageDraw.Draw(im)


def caption(d: ImageDraw.ImageDraw, text: str) -> None:
    d.rectangle([0, H - 58, W, H], fill=(235, 219, 178))
    d.text((40, H - 44), text, font=F_TXT, fill=INK)


def colour(v: float) -> tuple[int, int, int]:
    v = float(np.clip(v, -1, 1))
    end = POS if v > 0 else NEG
    t = abs(v)
    return tuple(int(BG[i] + t * (end[i] - BG[i])) for i in range(3))


def draw_map(d: ImageDraw.ImageDraw, env: GridEnv, x0: int, y0: int, cell: int, values=None, scale: float = 1.0,
             visited=None, agent=None, agent_col=INK) -> None:
    Hh, Ww = env.walls.shape
    for r in range(Hh):
        for c in range(Ww):
            if env.walls[r, c]:
                d.rectangle([x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell - 1, y0 + (r + 1) * cell - 1], fill=WALL)
    for s, (r, c) in enumerate(env.cells):
        box = [x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell - 1, y0 + (r + 1) * cell - 1]
        if values is not None:
            d.rectangle(box, fill=colour(values[s] / scale))
        elif visited is not None and s in visited:
            d.rectangle([box[0] + 2, box[1] + 2, box[2] - 2, box[3] - 2], fill=(213, 196, 161))
    if agent is not None:
        r, c = env.cells[agent]
        d.ellipse([x0 + c * cell + 3, y0 + r * cell + 3, x0 + (c + 1) * cell - 4, y0 + (r + 1) * cell - 4], fill=agent_col)


def title_scene(w: Writer) -> None:
    im, d = canvas()
    d.text((80, 220), "What does ALLO learn?", font=F_TITLE, fill=INK)
    d.text((80, 300), "A map of the environment, from random walks alone: the Laplacian representation",
           font=F_TXT, fill=INK)
    d.text((80, 340), "Replication of Gomez, Bowling & Machado (ICLR 2024) in PyTorch", font=F_TXT, fill=MUTED)
    d.text((80, 560), "Maksym Shkarupylo, KM51-mn  ·  Advanced Reinforcement Learning", font=F_TXT, fill=MUTED)
    w.add(im, 3 * FPS)


def task_scene(w: Writer, env: GridEnv, vec: np.ndarray) -> None:
    im, d = canvas()
    d.text((40, 30), "The task", font=F_H, fill=INK)
    d.text((40, 75), "No reward, no policy to learn. An agent wanders at random; from pairs of nearby states the network "
                     "must learn", font=F_TXT, fill=INK)
    d.text((40, 105), "the smallest eigenvectors of the graph Laplacian L = I − P (orange +, blue −).", font=F_TXT, fill=INK)
    cell = 14
    draw_map(d, env, 40, 190, 22)
    d.text((40, 490), f"{env.name}: {env.n_states} free cells", font=F_SMALL, fill=MUTED)
    for k, j in enumerate(range(1, 6)):
        x0 = 380 + k * 175
        draw_map(d, env, x0, 230, cell, vec[:, j], np.abs(vec[:, j]).max())
        d.text((x0 + 60, 200), f"e{j + 1}", font=F_H, fill=INK)
    d.text((380, 440), "Each eigenvector is smooth inside a room and changes sharply at doorways: it encodes how many steps",
           font=F_SMALL, fill=INK)
    d.text((380, 465), "apart states are for the agent, not how far apart they look.", font=F_SMALL, fill=INK)
    caption(d, "True eigenvectors e2–e6 (e1 is constant). This is the target; the network never sees it.")
    w.add(im, 5 * FPS)


def learning_scene(w: Writer, env: GridEnv, lam: np.ndarray, vec: np.ndarray) -> None:
    runs = {}
    for algo in ("allo", "ggdo"):
        p = ROOT / "runs" / f"video_{algo}" / "snapshots.pt"
        runs[algo] = torch.load(p, weights_only=False)["snaps"]
    n = min(len(runs["allo"]), len(runs["ggdo"]))
    last = cosine_similarity(runs["ggdo"][n - 1]["phi"][0], lam, vec)
    cost = (1 - last[-1]) / len(last)   # mean-cos lost to the last component alone, at the final snapshot
    cols, cell, x0, y0 = [1, 2, 3, 8, 9, 10], 11, 210, 140  # e2-e4 and e9-e11: the last one is where GGDO differs
    for i in range(n):
        im, d = canvas()
        step = runs["allo"][i]["step"]
        d.text((40, 30), "Learning from random walks: ALLO vs GGDO", font=F_H, fill=INK)
        d.text((W - 330, 34), f"gradient step {step:>6,}", font=F_H, fill=MUTED)
        for k, j in enumerate(cols):
            d.text((x0 + k * 175 + 62, y0 - 40), f"e{j + 1}", font=F_TXT, fill=INK)
        d.text((x0 + 3 * 175 - 16, y0 - 40), "…", font=F_TXT, fill=MUTED)
        rows = [("true", vec, None)]
        for algo, name in (("allo", "ALLO"), ("ggdo", "GGDO")):
            phi = runs[algo][i]["phi"][0]
            phi = phi / np.clip(np.linalg.norm(phi, axis=0), 1e-10, None)
            cos = cosine_similarity(phi, lam, vec)
            rows.append((name, phi, cos))
        for r, (name, M, cos) in enumerate(rows):
            yy = y0 + r * 172
            d.text((40, yy + 55), name, font=F_H, fill=INK)
            if cos is not None:
                d.text((40, yy + 95), f"cos {cos.mean():.3f}", font=F_TXT, fill=ACC if cos.mean() > 0.99 else MUTED)
            for k, j in enumerate(cols):
                v = M[:, j] * (np.sign(M[:, j] @ vec[:, j]) or 1.0)
                draw_map(d, env, x0 + k * 175, yy, cell, v, np.abs(vec[:, j]).max())
                if cos is not None:
                    d.text((x0 + k * 175 + 52, yy + 145), f"{cos[j]:.2f}", font=F_SMALL, fill=MUTED)
        caption(d, f"Both learn the leading eigenvectors. GGDO never finds the last one (e11): that alone costs it {cost:.2f}.")
        w.add(im, 2 if i else FPS)
    w.add(im, 3 * FPS)


def agent_scene(w: Writer) -> None:
    env = load_env("GridRoom-16")
    vecs = learned_vectors("R_perm_allo", "GridRoom-16", 2607)
    opts = option_policies(env, vecs)
    _, p_rand = explore(env, [], np.random.default_rng(1), trace=True)
    _, p_opt = explore(env, opts, np.random.default_rng(1), trace=True)
    cell, xs = 24, (60, 700)
    vis = [set(), set()]
    T = min(len(p_rand), len(p_opt))
    for t in range(T):
        for k, path in enumerate((p_rand, p_opt)):
            vis[k].add(path[t][0])
        if t % 2:
            continue
        im, d = canvas()
        d.text((40, 20), "The agent: eigenoptions built from ALLO's learned vectors", font=F_H, fill=INK)
        for k, (path, label) in enumerate(((p_rand, "random walk"), (p_opt, "random choice of moves + eigenoptions"))):
            s, o = path[t]
            col = INK if o < 0 else OPT_COL[(o // 2) % 4]
            draw_map(d, env, xs[k], 110, cell, visited=vis[k], agent=s, agent_col=col)
            d.text((xs[k], 72), label, font=F_TXT, fill=INK)
            d.text((xs[k], 620), f"step {t:>4}   visited {len(vis[k]):>3} / {env.n_states}", font=F_TXT, fill=INK)
            if k == 1 and o >= 0:
                d.text((xs[k] + 330, 620), f"option e{COMPONENTS[o // 2] + 1}{'+' if o % 2 == 0 else '−'}",
                       font=F_TXT, fill=col)
        caption(d, "An eigenoption follows one eigenvector up or down, which carries the agent through doorways.")
        w.add(im)
    w.add(im, 3 * FPS)


def summary_scene(w: Writer) -> None:
    rep = json.loads((ROOT / "project/results/replication.json").read_text())
    demo = json.loads((ROOT / "project/results/demo.json").read_text())
    g = rep["envs"]["GridRoom-4"]
    n_rep = sum(r["allo"]["verdict"] == "replicated" for r in rep["envs"].values())
    gm9 = rep["envs"]["GridMaze-9"]["allo"]
    dm = demo["GridRoom-16"]
    im, d = canvas()
    d.text((80, 80), "Results", font=F_TITLE, fill=INK)
    lines = [
        f"ALLO replicates the paper's Table 1 in {n_rep} of {len(rep['envs'])} gridworlds (5 seeds each).",
        f"GridRoom-4: ALLO {g['allo']['mean']:.3f} vs GGDO {g['ggdo']['mean']:.3f}  (paper {g['allo']['paper_mean']:.3f} vs "
        f"{g['ggdo']['paper_mean']:.3f}).",
        f"Pre-registered headline fails on GridMaze-9: one seed of five ended at {min(gm9['seeds']):.3f}.",
        f"Eigenoptions in GridRoom-16: {dm['allo']['mean_visited']:.0f} states visited in 1,000 steps, vs "
        f"{dm['primitives']['mean_visited']:.0f} for a random walk",
        f"(true eigenvectors: {dm['oracle']['mean_visited']:.0f}).",
    ]
    for k, line in enumerate(lines):
        d.text((80, 190 + 50 * k), line, font=F_TXT, fill=INK)
    d.text((80, 560), "Numbers from project/results/*.json; code and pre-registration in the repository.",
           font=F_SMALL, fill=MUTED)
    w.add(im, 6 * FPS)


def main() -> None:
    env = load_env("GridRoom-4")
    lam, vec = env.ground_truth(11)
    out = ROOT / "project/demo/allo_demo.mp4"
    w = Writer(out)
    title_scene(w)
    task_scene(w, env, vec)
    learning_scene(w, env, lam, vec)
    agent_scene(w)
    summary_scene(w)
    w.close()
    print(f"{out}  {w.n / FPS:.1f} s")


if __name__ == "__main__":
    main()
