# third_party/

Upstream code of the paper(s) being replicated, **unmodified** except for the patches listed here, one directory per repo.
Cloned repos are gitignored (`third_party/*/`); this table is the record that makes them re-creatable:

```
git clone <url> third_party/<dir> && git -C third_party/<dir> checkout <sha>
git -C third_party/<dir> apply ../patches/<dir>/*.patch          # if the table lists patches
```

Each repo runs in its own `uv` environment under `third_party/envs/<name>/` (DECIDE-01); run from the upstream directory with
`uv run --project ../envs/<name> python <script>`.

| Dir | Upstream URL | Commit SHA | Licence | Cloned | Env | Patches | Notes |
|---|---|---|---|---|---|---|---|
| `laplacian_dual_dynamics` | https://github.com/tarod13/laplacian_dual_dynamics | `b8156180133ab1d77e3ca03d7cefd96a4463ba6e` (2024-12-18) | MIT | 2026-09-23 | `envs/allo` (Python 3.11, late-2024 pins) | `0001-plot-without-wandb.patch` | ALLO (Gomez et al., ICLR 2024). No upstream dependency file. |
| `laprep` | https://github.com/pierriccardo/laprep | `bbd4a4cd8b7dc5392a871dbed17a3f3cd7239e4e` (2026-05-10) | MIT | 2026-09-23 | `envs/laprep` (Python 3.12, CPU torch) | — | Giorgi et al. 2026. README/`run_all.sh` name a missing `exps.py`; call `exp_main.py` directly. |

Patch notes:
- `laplacian_dual_dynamics/0001-plot-without-wandb.patch`: the eigenvector plot filename used `self.logger.id`, which is `None`
  without wandb (the README's default command), so every run crashed at the end (`src/trainer/laplacian_encoder.py:997`).
  One line; uses `"nowandb"` when there is no logger. Written with double quotes so it parses on Python 3.11.
