# Muninn-X: Revisiting Certified Step Caching for Flow-Matching Planners

Aymane Hamdaoui, Théo Palagi (Master MVA, ENS Paris-Saclay / Télécom Paris)

**Poster:** [`poster/poster_mamane.pdf`](poster/poster_mamane.pdf) (Théo's version:
[`poster/poster_theo.pdf`](poster/poster_theo.pdf)) · **Demo:** [`notebooks/demo.ipynb`](notebooks/demo.ipynb)

A diffusion or flow-matching planner turns noise into a plan in $N$ solver steps, one network call each.
[Muninn](https://arxiv.org/abs/2605.09999) (Puthumanaillam et al., 2026) skips calls by reusing the previous
network output and certifies, with a calibrated per-step error bound, that the final plan stays within $\eta$ of
the full-compute plan. We port it to flow matching and test that certificate on a Maze2D planner.

- **The certificate has a gap.** Its step-wise bound assumes the network ignores the error already accumulated
  (Proposition 1, [proof](docs/proof_prop1.md)). With flow matching, 64% of U-maze plans break the bound; with
  DDPM it holds but is 10 to 56 times too loose, so Muninn barely skips.
- **Fix 1: certify the final plan.** Calibrate any sampler end to end on the distance to the exact plan
  (Learn then Test, binomial test + Bonferroni): no assumption on how errors propagate.
- **Fix 2: a better sampler.** Extrapolate instead of reusing (on an AB2 grid), and skip where a small regressor
  predicts the skip is harmless for the final plan. Certified with Fix 1: 3 times fewer calls than Euler and up
  to 5 times fewer than Muninn at the same guarantee.

## Install

Python 3.10+ and PyTorch 2.2+ (the runs used Python 3.11, torch 2.11 + CUDA 12.8).

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate      # or any virtualenv / conda env
uv pip install -e ".[dev]"                                     # pip install -e ".[dev]" works too
pytest -q                                                      # 19 unit tests, a few seconds
```

For a CUDA build of PyTorch, install it first from the [PyTorch index](https://pytorch.org/get-started/locally/).
To run the notebook: `uv pip install jupyter`.

**Muninn's official code** (only for `e23_*`, `e25_*`, `e26_*`):

```bash
git clone https://github.com/gokulp01/Muninn ../Muninn-official
uv pip install --no-deps -e ../Muninn-official
```

### Data (Maze2D)

The planners are trained on D4RL Maze2D U-maze (`D4RL/pointmaze/umaze-v2` from Minari). The loader stitches the
episodes into one stream and caches it as `data/maze2d_streams/umaze.npy` on first use:

```bash
uv pip install "minari[hdf5,hf]" gymnasium-robotics
MINARI_DATASETS_PATH=data/minari python -c "import minari; minari.download_dataset('D4RL/pointmaze/umaze-v2')"
python -c "from muninnx.data.maze2d import load_stream; print(load_stream('umaze').shape)"   # builds the cache
```

Each plan is 128 steps of $[x, y, v_x, v_y, a_x, a_y]$ (position, velocity, action), normalised per dimension to
$[-1, 1]$; the planner is conditioned on the start state and the goal position.

## Quick start

[`notebooks/demo.ipynb`](notebooks/demo.ipynb) (about 1 minute on a GPU) loads the flow-matching U-maze planner,
samples plans with few and many steps, shows that a single reuse already breaks Muninn's step-wise bound, and
certifies Euler and AB2 samplers end to end (Fix 1).

## Repository

```
muninnx/                 the library
  data/                  2D toys, Maze2D windows and maze maps
  models/                velocity MLP (toys), 1D U-Net planner (Maze2D), flat / conditional wrappers
  fm/, diffusion/        flow-matching loss; VP / DDPM / DDIM samplers (cosine schedule)
  solvers/, sampling.py  Euler solver, full-compute sampling
  cache/                 Muninn: probe, score, calibrated bound, controller; our extrapolation policy
  baselines/fewsteps.py  uniform-grid samplers (Euler, AB2, RK4) and certification (LTT, Bonferroni)
  eval/, analysis/       distances, Wilson intervals, flow sensitivity (Jacobian-vector products)
  tasks.py               one interface for every model: load_task(ckpt) -> model on flat states + distance
scripts/                 training and the experiments behind the poster (below)
runs/                    trained checkpoints (below); experiment outputs are written next to them
notebooks/demo.ipynb     demo
docs/proof_prop1.md      proof of Proposition 1 (the gap in Muninn's proof)
poster/                  poster PDFs (MVA, Télécom and ENS colour versions)
tests/                   unit tests
```

### Checkpoints

| Checkpoint | Model | Used in |
|---|---|---|
| `runs/maze2d_umaze/maze_unet_cond/model.pt` | U-maze planner, flow matching (velocity) | Tables 1-2, Fig. 3, demo |
| `runs/maze2d_umaze/maze_unet_vp/model.pt` | U-maze planner, VP diffusion, $\varepsilon$-prediction, $T = 100$ | Tables 1-2 |
| `runs/maze2d_umaze/maze_unet_vp_x0/model.pt` | same, clean-plan prediction (Diffuser-style, clipped) | Section 7 |
| `runs/toy_checkerboard/`, `runs/toy_8gaussians_b16k/` | 2D toys, flow matching (MLP) | Table 1, Fig. 2 |
| `runs/ddpm_checkerboard/`, `runs/ddpm_8gaussians/` | 2D toys, VP diffusion (MLP) | Table 1 |

## Reproducing the poster

All scripts take `--device` (default: the GPU, with a memory cap) and write their results next to the checkpoint
(`<ckpt dir>/<experiment>/...`). Run them from the repository root.

**Training** (optional, the checkpoints above are provided)

```bash
python scripts/train_toy.py --dataset checkerboard --iters 30000 --batch 16384           # also: --dataset 8gaussians --out runs/toy_8gaussians_b16k/model.pt
python scripts/train_ddpm_toy.py --dataset checkerboard                     # also: --dataset 8gaussians
python scripts/train_traj.py --arch maze_unet --dataset maze-umaze --iters 150000 --out runs/maze2d_umaze/maze_unet_v2/model.pt
python scripts/train_traj.py --arch maze_unet --dataset maze-umaze --cond --init runs/maze2d_umaze/maze_unet_v2/model.pt --iters 40000 --out runs/maze2d_umaze/maze_unet_cond/model.pt
python scripts/train_traj.py --arch maze_unet --dataset maze-umaze --cond --objective ddpm --T 100 --iters 190000 --out runs/maze2d_umaze/maze_unet_vp/model.pt
python scripts/train_traj.py --arch maze_unet --dataset maze-umaze --cond --objective ddpm_x0 --T 100 --init runs/maze2d_umaze/maze_unet_vp/model.pt --iters 50000 --out runs/maze2d_umaze/maze_unet_vp_x0/model.pt
```

**Table 1: does Muninn's bound hold?** (oracle audit with the exact reuse errors, forbidden first / last 10 steps)

```bash
for m in toy_checkerboard toy_8gaussians_b16k ddpm_checkerboard ddpm_8gaussians maze2d_umaze/maze_unet_cond maze2d_umaze/maze_unet_vp; do
  python scripts/e20_certificate_audit.py --ckpt runs/$m/model.pt --forbid 10 --out runs/$m/e20_forbid10/results.json
  python scripts/e20_stepwise.py --ckpt runs/$m/model.pt --e20 runs/$m/e20_forbid10/results.json --out runs/$m/e20_forbid10/stepwise.json
done
PYTHONPATH=scripts python scripts/e20_table1.py                              # LaTeX rows
```

**Table 2: certified calls on the U-maze planners** (3 seeds; 4000 calibration and 20 000 test tasks)

```bash
for s in 0 1 2; do
  python scripts/e19_policy_maze.py --ckpt runs/maze2d_umaze/maze_unet_cond/model.pt --baselines --out e22 --seed $s   # FM: Euler, AB2, ours
  python scripts/e19_policy_maze.py --ckpt runs/maze2d_umaze/maze_unet_cond/model.pt --base euler --tiers free --policy-only --out e24_euler --seed $s   # ours on Euler-100
  python scripts/e22_muninn_own.py --ckpt runs/maze2d_umaze/maze_unet_cond/model.pt --seed $s                         # Muninn (re-implementation), own certificate
  python scripts/e21_vp_policy.py --ckpt runs/maze2d_umaze/maze_unet_vp/model.pt --out e22 --seed $s                  # VP + DDPM: static, Muninn, ours
  python scripts/e23_official_muninn.py --ckpt runs/maze2d_umaze/maze_unet_cond/model.pt --seed $s                    # Muninn's official code (FM)
  python scripts/e23_official_muninn.py --ckpt runs/maze2d_umaze/maze_unet_vp/model.pt --seed $s                      # Muninn's official code (VP)
done
python scripts/e22_table.py                                                  # summary
PYTHONPATH=scripts python scripts/e22_latex.py --euler-base                  # LaTeX rows
```

**Figures and section 7**

```bash
python scripts/poster_fig_ridge.py                                           # Fig. 2: valley vs ridge (checkerboard)
PYTHONPATH=.:scripts python scripts/e25_maze_examples.py --eta 0.1           # Fig. 3: same task, four samplers
python scripts/e26_muninn_bfull.py --ckpt runs/maze2d_umaze/maze_unet_vp/model.pt --seed 0      # Muninn near its own budget scale
python scripts/e26_muninn_bfull.py --ckpt runs/maze2d_umaze/maze_unet_vp_x0/model.pt --seed 0
```

`scripts/e10_predictability.py` holds the features and the regressor of our policy (imported by `e19`, `e21`,
`e25`).

## Reference

G. Puthumanaillam, H. Jiang, R. Hernandez, J. Fuentes, P. Padrao, L. Bobadilla, M. Ornik. *Muninn: your
trajectory diffusion model but faster.* RSS 2026, [arXiv:2605.09999](https://arxiv.org/abs/2605.09999).
Code: [github.com/gokulp01/Muninn](https://github.com/gokulp01/Muninn).
