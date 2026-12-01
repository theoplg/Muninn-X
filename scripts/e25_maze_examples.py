"""E25: example U-maze plans behind Table 2 (FM planner): exact plan, certified uniform base solver, ours (certified
threshold, same base) and Muninn's official code (budget = eta), on the same E22 test contexts.

    PYTHONPATH=.:scripts python scripts/e25_maze_examples.py --eta 0.1                 # Euler base (E24)
    PYTHONPATH=.:scripts python scripts/e25_maze_examples.py --eta 0.1 --base ab2      # AB2 base (E22)

Everything is replayed on the same GPU from the run that certified ours (E24 for --base euler, E22 for ab2), seed
--seed: the test contexts (RNG calls of e19_policy_maze.py), our cost regressor ("free" tier, retrained exactly as in
E19: same ghost chains on the same base grid, same split, same seed) and the certified knobs (uniform step count from
E22, our threshold tau from the run). Muninn uses the E23 calibrator of the same seed.
Writes poster/figures/fig_maze_examples.pdf and <ckpt dir>/e25/examples_<base>_eta<eta>.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e10_predictability import ab2_states, fit_regressor  # noqa: E402
from e19_policy_maze import propagate  # noqa: E402
from e23_official_muninn import run_official  # noqa: E402

from muninn import Calibrator
from muninnx.baselines.fewsteps import sample_ab2, sample_rk4
from muninnx.cache.extrap_policy import run_extrap_ab2
from muninnx.data.maze2d import Maze2DWindows
from muninnx.data.maze_maps import MAPS
from muninnx.sampling import sample_full
from muninnx.solvers.euler import EulerSolver
from muninnx.tasks import load_task
from muninnx.utils.misc import get_device, save_json, seed_all

CM = 1 / 2.54
import os  # noqa: E402
PALETTE = os.environ.get("PALETTE", "mva")   # mva | telecom (poster_mamane variants; telecom writes *_tp.pdf)
COL = {"exact": "#1b1d33", "base": "#6f7fc0", "ours": "#a8336f", "muninn": "#00737a"}   # poster_mamane, MVA
INK, WALL, MARK = "#1b1d33", "#e4e0ec", "#241c6b"
if PALETTE == "telecom":                     # Télécom Paris: red BF1238, black, grey C6C6C6, website teal 00ACAD
    COL = {"exact": "#32373c", "base": "#7a7a7a", "ours": "#bf1238", "muninn": "#00acad"}
    INK, WALL, MARK = "#1a1a1a", "#ececec", "#1a1a1a"
if PALETTE == "ens":                         # ENS Paris-Saclay / U. Paris-Saclay charter (ensps-colorscheme)
    COL = {"exact": "#313e48", "base": "#7c878f", "ours": "#c60b46", "muninn": "#00778b"}   # ENS teal 00778B
    INK, WALL, MARK = "#1e1e1e", "#e3ecee", "#005a69"


def _sans():
    import os
    import matplotlib.font_manager as fm
    root = "/usr/share/texlive/texmf-dist/fonts/opentype/adobe/sourcesanspro/"
    for f in ("SourceSansPro-Regular.otf", "SourceSansPro-Semibold.otf"):
        if os.path.exists(root + f):
            fm.fontManager.addfont(root + f)
    plt.rcParams.update({"font.family": "Source Sans Pro", "mathtext.fontset": "stixsans", "pdf.fonttype": 3})


def draw(task, dev, plans, nfe, d, args):
    """Top row: maze panels, one per context (the exact plan as a wide pale road, the three samplers on top).
    Bottom row: each sampler's distance d to the exact plan, against the tolerance eta (dashed line)."""
    _sans()
    ds = Maze2DWindows("umaze", H=task.H, device=dev)
    xy = {m: ds.unnormalize(x[:, : task.Dx].to(dev).reshape(-1, task.H, 6)).cpu()[..., :2] for m, x in plans.items()}
    grid = MAPS["umaze"]
    Hc, Wc = len(grid), len(grid[0])
    base = "AB2" if args.base == "ab2" else "Euler"
    lab = {"exact": "exact plan", "base": f"{base}, certified", "ours": "ours, certified",
           "muninn": "Muninn [1], official code"}
    short = {"base": base, "ours": "ours", "muninn": "Muninn"}
    sty = {"exact": dict(lw=7, alpha=0.18, ls="-", z=2), "base": dict(lw=2.2, alpha=1, ls=":", z=3),
           "ours": dict(lw=2.2, alpha=1, ls="-", z=4), "muninn": dict(lw=2.2, alpha=1, ls="--", z=3)}
    n = len(args.idx)
    fig = plt.figure(figsize=(8.2 * CM * n, 13.4 * CM))
    gs = fig.add_gridspec(2, n, height_ratios=[3.0, 1.2], hspace=0.06, wspace=0.06)
    for j in range(n):
        ax = fig.add_subplot(gs[0, j])
        for i, r in enumerate(grid):
            for jj, ch in enumerate(r):
                if ch == "#":
                    ax.add_patch(plt.Rectangle((jj - Wc / 2, Hc / 2 - i - 1), 1, 1, color=WALL, lw=0))
        for m in ("exact", "base", "ours", "muninn"):
            tr, st = xy[m][j], sty[m]
            ax.plot(tr[:, 0], tr[:, 1], color=COL[m], lw=st["lw"], ls=st["ls"], alpha=st["alpha"], zorder=st["z"],
                    solid_capstyle="round", label=lab[m] if j == 0 else None)
        p0 = xy["exact"][j]
        ax.scatter(p0[0, 0], p0[0, 1], s=70, color=MARK, zorder=5)
        ax.scatter(p0[-1, 0], p0[-1, 1], s=190, marker="*", color=MARK, zorder=5)
        ax.set_title(f"task {j + 1}", fontsize=13, color=MARK, pad=2)
        ax.set_aspect("equal"); ax.set_xlim(-Wc / 2, Wc / 2); ax.set_ylim(-Hc / 2, Hc / 2); ax.axis("off")
        # distance to the exact plan vs the tolerance
        bx = fig.add_subplot(gs[1, j])
        ms = ("base", "ours", "muninn")
        vals = [float(d[m][j]) for m in ms]
        ys = list(range(len(ms)))[::-1]
        lo = 0.004
        bx.barh(ys, [v - lo for v in vals], left=lo, color=[COL[m] for m in ms], height=0.62)
        for y, v, m in zip(ys, vals, ms):
            over = v > args.eta
            bx.text(max(v, args.eta) * 1.15, y, f"{v:.2f}" + (" > \u03b7" if over else ""), va="center",
                    fontsize=10.5, color=COL["ours"] if over else INK, fontweight="semibold" if over else "normal")
            bx.text(1.0, y, f"{nfe[m][j]:.0f} calls", transform=bx.get_yaxis_transform(), ha="right", va="center",
                    fontsize=10.5, color="#535565")          # call counts: a right-aligned column
        bx.axvline(args.eta, color=INK, ls="--", lw=1.4)
        bx.set_xscale("log"); bx.set_xlim(lo, 150)
        bx.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"], fontsize=10)
        bx.set_yticks(ys, [short[m] for m in ms] if j == 0 else [], fontsize=11.5)
        bx.tick_params(axis="y", length=0)
        for sp in ("top", "right", "left"):
            bx.spines[sp].set_visible(False)
    fig.text(0.5, 0.075, f"distance d to the exact plan (log scale); dashed line: tolerance \u03b7 = {args.eta:g}",
             ha="center", fontsize=11.5, color="#535565")
    fig.legend(loc="lower center", ncol=4, fontsize=13, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.6)
    fig.subplots_adjust(bottom=0.16)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out = args.out.replace(".pdf", {"telecom": "_tp.pdf", "ens": "_ens.pdf"}.get(PALETTE, ".pdf"))
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, transparent=True)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/maze2d_umaze/maze_unet_cond/model.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--base", choices=["euler", "ab2"], default="euler")
    p.add_argument("--idx", type=int, nargs="+", default=[0, 1, 2], help="E22 test contexts to draw")
    p.add_argument("--out", default="poster/figures/fig_maze_examples.pdf")
    p.add_argument("--device", default="auto")
    p.add_argument("--replot", action="store_true", help="redraw from the saved plans (no network runs)")
    args = p.parse_args()
    if args.replot:
        dev = torch.device("cpu")
        task = load_task(args.ckpt, dev)
        sv = torch.load(Path(args.ckpt).parent / "e25" / f"plans_{args.base}_eta{args.eta}.pt")
        plans, nfe = sv["plans"], sv["nfe"]
        args.idx = sv["idx"]
        d = {m: task.dist(plans["exact"], x) for m, x in plans.items()}
        return draw(task, dev, plans, nfe, d, args)

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ck = Path(args.ckpt)
    e22 = json.load(open(ck.parent / "e22" / f"seed{args.seed}" / "results.json"))
    ours_run = e22 if args.base == "ab2" else json.load(open(ck.parent / "e24_euler" / f"seed{args.seed}" / "results.json"))
    a = ours_run["args"]
    row = lambda R, m: next(r for r in R["results"] if r["method"] == m and r["eta"] == args.eta)
    n_base, tau = int(row(e22, args.base)["param"]), row(ours_run, "free")["param"]

    # ---- replay E19 / E22 (seed, draws, ghost chains, split, regressor) ----
    seed_all(args.seed)
    dev = get_device(args.device)
    task = load_task(args.ckpt, dev)
    model, N = task.model, a["n_steps"]
    h, ts = 1.0 / N, [k / N for k in range(N)]
    task.probe_cost()                                     # as in E19 (private generator: no RNG shift)
    x0 = {s: task.noise(a[f"n_{s}"], dev) for s in ("fit", "cal", "test")}
    E, feats = {}, []
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)

    def record(k, ctx):
        E[k] = ctx["v_true"] - ctx["v_ext"]
        feats.append(ctx["feats"]["free"])

    run_extrap_ab2(model, x0["fit"], N, lambda k, c: torch.rand(c["x"].shape[0], device=dev, generator=gen)
                   < a["p_extrap"], a["max_lag"], need_probe=True, record=record, base=args.base)
    states = ab2_states(model, x0["fit"], N) if args.base == "ab2" else \
        sample_full(model, EulerSolver(N), x0["fit"], return_traj=True)[1][:N]
    Ge = propagate(model, states, ts, h, E)
    del states
    ks = sorted(E)
    c = torch.cat([torch.log(h * Ge[k] + 1e-12) for k in ks])
    X = torch.cat(feats)
    perm = torch.randperm(c.shape[0], device=dev)
    reg = fit_regressor(X[perm[: int(0.8 * c.shape[0])]], c[perm[: int(0.8 * c.shape[0])]], seed=args.seed)
    del E, feats, X

    # ---- the four plans on the chosen test contexts ----
    xc = x0["test"][args.idx]
    plans, nfe = {}, {}
    plans["exact"] = sample_rk4(model, a["n_ref"], xc); nfe["exact"] = None
    plans["base"] = sample_ab2(model, n_base, xc) if args.base == "ab2" else sample_full(model, EulerSolver(n_base), xc)
    nfe["base"] = torch.full((len(args.idx),), float(n_base))
    dec = lambda k, ctx: torch.exp(reg(ctx["feats"]["free"])) <= tau
    plans["ours"], n_ours, _ = run_extrap_ab2(model, xc, N, dec, a["max_lag"], base=args.base)
    nfe["ours"] = n_ours.float()
    calib = Calibrator.load(str(ck.parent / "e23" / f"seed{args.seed}" / "calibrator.npz"))
    res, info = run_official(task, EulerSolver(N), xc, False, calibrator=calib, eta=args.eta, forbid=5,
                             return_info=True)
    plans["muninn"], nfe["muninn"] = res.trajectories, torch.as_tensor(info.n_evals).float()
    d = {m: task.dist(plans["exact"], x).cpu() for m, x in plans.items()}
    torch.save({"plans": {m: x.cpu() for m, x in plans.items()}, "nfe": nfe, "idx": args.idx},
               ck.parent / "e25" / f"plans_{args.base}_eta{args.eta}.pt")

    draw(task, dev, plans, nfe, d, args)
    out = {"args": vars(args), "n_base": n_base, "tau": tau,
           "per_context": [{m: {"nfe": None if nfe[m] is None else nfe[m][j].item(), "d_exact": d[m][j].item()}
                            for m in plans} for j in range(n)]}
    save_json(out, ck.parent / "e25" / f"examples_{args.base}_eta{args.eta}.json")
    print(json.dumps(out["per_context"], indent=1))


if __name__ == "__main__":
    main()
