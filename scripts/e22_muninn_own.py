"""E22 (FM part): Muninn under its OWN certificate on the U-maze FM planner.

    python scripts/e22_muninn_own.py --ckpt runs/maze2d_umaze/maze_unet_cond/model.pt --seed 0

Muninn's guarantee P(d > eta) <= alpha is stated for d = distance to the FULL chain it accelerates (Euler-100,
same noise), with the budget set to eta and U(s) fitted at level alpha / |T_cache| (paper Sec. IV). The rest of E22
certifies every method against the exact ODE (RK4-400), so this row is evaluated separately, against both
references:
  p_viol_full  = P(d(x_Euler-100, x_Muninn) > eta)   what Muninn promises (<= alpha)
  p_viol_exact = P(d(x_exact, x_Muninn) > eta)       what a user of the plan gets
Writes <ckpt dir>/e22/seed<s>/muninn_own.json.
"""
import argparse
import math
from pathlib import Path

import torch

from muninnx.baselines.fewsteps import sample_rk4
from muninnx.cache.calibrate import ConformalUpperBound, collect_calibration_pairs
from muninnx.cache.controller import MuninnConfig, cache_steps, muninn_sample
from muninnx.eval.paired import wilson_ci
from muninnx.sampling import sample_full
from muninnx.solvers.euler import EulerSolver
from muninnx.tasks import load_task
from muninnx.utils.misc import get_device, save_json, seed_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n-steps", type=int, default=100)
    p.add_argument("--n-ref", type=int, default=400)
    p.add_argument("--n-fit", type=int, default=2000)
    p.add_argument("--n-test", type=int, default=20000)
    p.add_argument("--chunk", type=int, default=5000)
    p.add_argument("--etas", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--max-lag", type=int, default=10)
    p.add_argument("--forbid", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_all(1000 + args.seed)                    # fresh noise, independent of the E19 / E22 splits
    dev = get_device(args.device)
    task = load_task(args.ckpt, dev)
    model, N = task.model, args.n_steps
    c_probe = task.probe_cost()
    mcfg = MuninnConfig(eta=0.0, alpha=args.alpha, forbid_prefix=args.forbid, forbid_suffix=args.forbid,
                        max_lag=args.max_lag, gamma=1 / math.sqrt(task.H))
    steps = cache_steps(N, mcfg)
    pairs = collect_calibration_pairs(model, EulerSolver(N), task.noise(args.n_fit, dev), steps, max_lag=args.max_lag)
    bound = ConformalUpperBound().fit(pairs["s"], pairs["eps"], args.alpha / len(steps), seed=args.seed)
    del pairs

    x0 = task.noise(args.n_test, dev)
    parts = range(0, args.n_test, args.chunk)
    ref_full = [sample_full(model, EulerSolver(N), x0[s:s + args.chunk]) for s in parts]
    ref_exact = [sample_rk4(model, args.n_ref, x0[s:s + args.chunk]) for s in parts]
    d_euler = torch.cat([task.dist(e, f) for e, f in zip(ref_exact, ref_full)])
    print(f"{task.name}: Euler-100 vs exact: median d {d_euler.median():.4f}, p95 {d_euler.quantile(0.95):.4f}",
          flush=True)

    rows = []
    for eta in args.etas:
        df, de, cost = [], [], []
        for s, rf, rx in zip(parts, ref_full, ref_exact):
            x, info = muninn_sample(model, EulerSolver(N), x0[s:s + args.chunk], bound,
                                    MuninnConfig(**{**mcfg.__dict__, "eta": eta}))
            df.append(task.dist(rf, x)); de.append(task.dist(rx, x))
            cost.append(info["nfe"].float() + c_probe * info["reused"].sum(0).float())
        df, de, cost = torch.cat(df), torch.cat(de), torch.cat(cost)
        kf, ke, n = int((df > eta).sum()), int((de > eta).sum()), df.numel()
        rows.append({"eta": eta, "cost": cost.mean().item(),
                     "p_viol_full": kf / n, "p_viol_full_ci": list(wilson_ci(kf, n)),
                     "p_viol_exact": ke / n, "p_viol_exact_ci": list(wilson_ci(ke, n)),
                     "E_d_full": df.mean().item(), "E_d_exact": de.mean().item()})
        r = rows[-1]
        print(f"eta={eta:<6} cost {r['cost']:6.1f} | P(d to Euler-100 > eta) {r['p_viol_full']:.4f} "
              f"[{r['p_viol_full_ci'][0]:.4f}, {r['p_viol_full_ci'][1]:.4f}] | P(d to exact > eta) "
              f"{r['p_viol_exact']:.4f}", flush=True)

    out = Path(args.ckpt).parent / "e22" / f"seed{args.seed}" / "muninn_own.json"
    save_json({"args": vars(args), "probe_cost": c_probe, "euler100_vs_exact_median": d_euler.median().item(),
               "results": rows}, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
