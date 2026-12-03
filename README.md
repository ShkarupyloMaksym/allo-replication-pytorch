# ALLO replication in PyTorch

Maksym Shkarupylo, KM51-mn — Advanced Reinforcement Learning (ARL-2026), replication mini-project.

Replication of Gomez, Bowling & Machado, *Proper Laplacian Representation Learning* (ICLR 2024): the Augmented
Lagrangian Laplacian Objective (ALLO) and the authors' GGDO baseline, ported from the authors' JAX code
(`laplacian_dual_dynamics@b815618`, MIT) to PyTorch, plus an extension (does the error track connectivity λ₂ or the
number of holes b₁?). This repository holds the code and the aggregated results (`project/results/*.json`).

## Install

    uv sync                      # or: pip install -r requirements.txt   (Python 3.12)

## Run

    # one replication arm (5 environments x 5 seeds trained as one batched model; resumes from runs/<name>/resume.pt)
    uv run python -m project.allo.train --name R_perm_allo --algo allo \
        --envs GridMaze-7 GridMaze-9 GridRoom-4 GridRoom-16 GridMaze-19 \
        --seeds 2607 5719 5390 1384 6484 --permute-every 20000
    # all runs in order on a local GPU, or as Kaggle notebooks:
    project/scripts/queue.sh
    uv run python -m project.kaggle.make_kernels [--push]
    # tables, figures, numbers.tex and project/results/*.json from runs/
    uv run python -m project.analysis.analyze
    # eigenoption coverage check and video
    uv run python -m project.demo.eigenoptions --gif
    uv run python -m project.demo.video
    # tests
    uv run pytest tests/test_allo_port.py

TensorBoard logs are written to `runs/<name>/tb/` (`uv run tensorboard --logdir runs`).

## Layout

- `project/allo/` — port: `train.py` (ALLO, GGDO, batched members), `envs.py`, `metric.py`, `extension_layouts.py`;
  `layouts/` are the authors' gridworlds (MIT, `LICENSE-upstream`).
- `project/analysis/analyze.py` — every reported number; writes `project/results/`.
- `project/demo/` — eigenoption coverage check and demo video.
- `project/kaggle/`, `project/scripts/` — how the runs were executed.
- `third_party/` — the upstream commit and our patch to it (the upstream code itself is not copied here).

## Licence

MIT (`LICENSE`). The gridworld layouts in `project/allo/layouts/` come from the authors' repository, also MIT
(`project/allo/layouts/LICENSE-upstream`).

## AI use

Claude (Anthropic) assisted with the port, the pipeline, reviews and drafting; see the report's Acknowledgments.
