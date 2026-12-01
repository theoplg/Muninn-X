"""E26: Muninn's OFFICIAL code at its own operating points (eta = fractions of B_full, as its muninn_eta_probe.py
suggests), on the VP U-maze planners, with three readings of the result:

    python scripts/e26_muninn_bfull.py --ckpt runs/maze2d_umaze/maze_unet_vp/model.pt --seed 0      # eps model
    python scripts/e26_muninn_bfull.py --ckpt runs/maze2d_umaze/maze_unet_vp_x0/model.pt --seed 0   # clean-plan twin

Reuses E23's calibrator (<ckpt dir>/e23/seed<s>/calibrator.npz) and E23's test plans / sampler noise (e22_data,
--skip-replay semantics: same sizes, seeds and distribution). Per eta = f * B_full:
  muninn      their cached_sample_loop: NFE, d to the full chain (mean / median / p95), P(d > eta), and the
              over-estimation budget_spent / d (median over plans): how much certified error it charged per unit of
              actual error
  uniform     their loop with a FIXED mask: as many calls as Muninn's mean NFE, computed steps evenly spaced over the
              cacheable steps (same cache variable, same forbidden steps)
  muninn-freq the same with the steps Muninn recomputes most often (Muninn's average schedule, not adaptive)
Scale of d (same test plans): full chain vs full chain with other sampler noise (same x_T), and vs a full chain from
another x_T (same condition, i.e. another plan for the same task).
Writes <ckpt dir>/e26/seed<s>/results.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from muninn import Calibrator, ddpm_sensitivity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e21_vp_policy import make_solver as e21_solver  # noqa: E402
from e23_official_muninn import MuninnXAdapter, e22_data, run_official, split, test_solver  # noqa: E402

from muninnx.eval.paired import wilson_ci
from muninnx.sampling import sample_full
from muninnx.tasks import load_task
from muninnx.utils.misc import get_device, save_json, seed_all

FRACS = [0.125, 0.25, 0.5, 1.0, 2.0]


class MaskCal:
    """Fake calibrator for their loop: U = 0 on the steps to reuse (always fits), +inf elsewhere (recompute)."""

    def __init__(self, reuse):
        self.reuse = set(reuse)

    def U(self, i, s):
        return np.zeros(len(s)) if i in self.reuse else np.full(len(s), np.inf)


def stats(d, eta):
    n, k = d.numel(), int((d > eta).sum())
    return {"E_d": d.mean().item(), "d_p50": d.median().item(), "d_p95": d.quantile(0.95).item(),
            "p_viol": k / n, "p_viol_ci": list(wilson_ci(k, n))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--e22", default="runs/maze2d_umaze/maze_unet_vp/e22/seed{s}/results.json")
    p.add_argument("--calib", default=None, help="default: <ckpt dir>/e23/seed<s>/calibrator.npz")
    p.add_argument("--fracs", type=float, nargs="+", default=FRACS)
    p.add_argument("--n-calib", type=int, default=8000, help="only to replay E23's RNG draws")
    p.add_argument("--forbid", type=int, default=5)
    p.add_argument("--out", default="e26")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_all(args.seed)
    dev = get_device(args.device)
    task = load_task(args.ckpt, dev)
    cfg = torch.load(args.ckpt, map_location="cpu")["cfg"]
    assert cfg.get("objective") in ("ddpm", "ddpm_x0"), "VP models only"
    x0mode = cfg.get("objective") == "ddpm_x0"
    T, vp, Dx = cfg.get("T", 100), True, task.Dx
    full = (lambda s, xc: run_official(task, s, xc, vp).trajectories) if x0mode else \
        (lambda s, xc: sample_full(task.model, s, xc))
    a22 = json.load(open(args.e22.format(s=args.seed)))["args"]
    chunk = a22["chunk"]
    t0 = time.time()
    x = e22_data(task, dev, vp, args.seed, a22, args.n_calib)
    tests = split(x["test"], chunk)
    solvers = [test_solver(T, Dx, vp, args.seed, i) for i in range(len(tests))]
    refs = [full(s, xc) for s, xc in zip(solvers, tests)]
    print(f"{task.name} ({cfg.get('objective')}): {x['test'].shape[0]} test plans, references done "
          f"({time.time() - t0:.0f} s)", flush=True)

    # ---- scale of d: another sampler noise (same x_T), another x_T (same condition) ----
    g = torch.Generator(device=dev).manual_seed(777 + args.seed)
    d_noise, d_plan = [], []
    for i, (xc, ref) in enumerate(zip(tests, refs)):
        d_noise.append(task.dist(ref, full(e21_solver(T, Dx, "test", i, args.seed + 1000), xc)))
        xo = xc.clone()
        xo[:, :Dx] = task.noise(xc.shape[0], dev, generator=g)[:, :Dx]
        d_plan.append(task.dist(ref, full(solvers[i], xo)))
    scale = {"other_noise": stats(torch.cat(d_noise), float("inf")),
             "other_plan": stats(torch.cat(d_plan), float("inf"))}
    print(f"scale: d(full, full other noise) mean {scale['other_noise']['E_d']:.3f} | d(full, full other x_T) mean "
          f"{scale['other_plan']['E_d']:.3f} ({time.time() - t0:.0f} s)", flush=True)

    # ---- B_full from E23's calibrator (their eta_probe formula) ----
    calib = Calibrator.load(args.calib or str(Path(args.ckpt).parent / "e23" / f"seed{args.seed}" / "calibrator.npz"))
    t_cache = list(range(args.forbid, T - args.forbid))
    ad = MuninnXAdapter(task, solvers[0], vp)
    A = ddpm_sensitivity(ad.alphas_cumprod())["A"]
    st = calib.meta["stats"]
    b_full = float(sum(ad.gamma * A[i] * calib.U(i, np.array([(st[str(i)] if str(i) in st else st[i])["s_med"]]))[0] for i in t_cache))
    print(f"B_full = {b_full:.4g}", flush=True)

    def run(cal, eta):
        nfe, d, spent, rps = [], [], [], 0
        for i, (s, xc) in enumerate(zip(solvers, tests)):
            res, info = run_official(task, s, xc, vp, calibrator=cal, eta=eta, forbid=args.forbid, return_info=True)
            nfe.append(torch.as_tensor(info.n_evals, dtype=torch.float64))
            d.append(task.dist(refs[i], res.trajectories).double().cpu())
            spent.append(torch.as_tensor(info.budget_spent, dtype=torch.float64))
            rps = rps + info.recompute_per_step
        return torch.cat(nfe), torch.cat(d), torch.cat(spent), rps

    rows = []
    for f in args.fracs:
        eta = f * b_full
        nfe, d, spent, rps = run(calib, eta)
        over = (spent / d.clamp_min(1e-12))[spent > 0]
        row = {"frac": f, "eta": eta, "muninn": {"nfe": nfe.mean().item(), "nfe_min": nfe.min().item(),
               "nfe_max": nfe.max().item(), **stats(d, eta), "spent_mean": spent.mean().item(),
               "overestimate_p50": over.median().item() if over.numel() else None}}
        n_c = int(round(nfe.mean().item())) - 2 * args.forbid           # computed cacheable steps
        n_c = max(0, min(len(t_cache), n_c))
        uni = {t_cache[int(j)] for j in np.round(np.linspace(0, len(t_cache) - 1, n_c))} if n_c else set()
        frq = {t_cache[j] for j in np.argsort(-np.asarray(rps)[t_cache], kind="stable")[:n_c]}
        for name, comp in (("uniform", uni), ("muninn_freq", frq)):
            nb, db, _, _ = run(MaskCal(set(t_cache) - comp), 1.0)
            row[name] = {"nfe": nb.mean().item(), **stats(db, eta)}
        rows.append(row)
        m, u, q = row["muninn"], row["uniform"], row["muninn_freq"]
        print(f"f={f:<5} eta={eta:7.3f} | Muninn NFE {m['nfe']:5.1f} d mean {m['E_d']:.3f} p95 {m['d_p95']:.3f} "
              f"viol {m['p_viol']:.4f} spent/d {m['overestimate_p50'] or float('nan'):6.1f} | uniform NFE "
              f"{u['nfe']:5.1f} d mean {u['E_d']:.3f} p95 {u['d_p95']:.3f} | freq NFE {q['nfe']:5.1f} d mean "
              f"{q['E_d']:.3f} p95 {q['d_p95']:.3f} ({time.time() - t0:.0f} s)", flush=True)

    out = Path(args.ckpt).parent / args.out / f"seed{args.seed}" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json({"args": vars(args), "objective": cfg.get("objective"), "B_full": b_full, "n_test": x["test"].shape[0],
               "scale": scale, "rows": rows}, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
