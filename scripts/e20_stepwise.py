"""Step-by-step audit of the E20 oracle: where does Muninn's deterministic recursion break?

With the exact reuse errors e_k, the paper's claims are deterministic inequalities, checkable at every step:
  (local, Eq. 1 / appendix Eq. 94)  ||Delta_{k+1}|| <= K_k ||Delta_k|| + L'_k ||e_k||
  (running, appendix Eq. 95)       ||Delta_{k+1}|| <= B_{k+1},   B_{k+1} = K_k B_k + L'_k ||e_k||,  B_0 = 0
  (final, Eq. 5)                   d = Gamma ||Delta_N|| <= Gamma B_N  (= the E20 check)
Same oracle as scripts/e20_certificate_audit.py (decisions, e_k at the cached state, max lag, forbidden zones), with
the budget eta read from the E20 results.json of the model. Per sample and step it records whether the local and
running inequalities fail (any excess, and excess > 1% / > 10%), split into recompute and reuse steps.
--double runs the model and the states in float64, so that near-equalities (e_k = 0 at recompute steps) are not
decided by rounding. Writes <ckpt dir>/e20/stepwise.json unless --out is given.

    PYTHONPATH=.:scripts python scripts/e20_stepwise.py --ckpt runs/toy_checkerboard/model.pt --double
"""
import argparse
import json
import math
from pathlib import Path

import torch

from e20_certificate_audit import make_solver
from muninnx.cache.bound import sensitivity_weights
from muninnx.cache.controller import MuninnConfig, cache_steps
from muninnx.tasks import load_task
from muninnx.utils.misc import get_device, seed_all

RTOL, ATOL = 1e-5, 1e-7          # float32; --double uses 1e-9, 1e-14


@torch.no_grad()
def oracle_steps(model, solver, x0, eta, L, gamma, cacheable, max_lag, Dx):
    N, B, dev = solver.n_steps, x0.shape[0], x0.device
    xf, xc, cache = x0, x0, None
    budget = torch.full((B,), float(eta), device=dev)
    lag = torch.zeros(B, dtype=torch.long, device=dev)
    b_paper = torch.zeros(B, device=dev)
    run = torch.zeros(B, device=dev)
    loc_v = torch.zeros(N, B, dtype=torch.bool)
    loc_r = torch.zeros(N, B)                             # lhs / rhs of the local inequality
    run_v = torch.zeros(N, B, dtype=torch.bool)
    reused = torch.zeros(N, B, dtype=torch.bool)
    active = torch.zeros(N, B, dtype=torch.bool)          # Delta_k != 0 before the step
    for k in range(N):
        t = solver.t(k)
        out_f, out_c = model(xf, t), model(xc, t)
        if cache is None or k not in cacheable:
            reuse = torch.zeros(B, dtype=torch.bool, device=dev)
            cost = torch.zeros(B, device=dev)
        else:
            cost = gamma * L[k] * (out_c - cache).norm(dim=1)
            reuse = (cost <= budget) & (lag < max_lag)
        used = torch.where(reuse[:, None], cache, out_c) if cache is not None else out_c
        e = (out_c - used).norm(dim=1)
        b_paper += gamma * L[k] * e
        cache = used
        budget = torch.where(reuse, budget - cost, budget)
        lag = torch.where(reuse, lag + 1, torch.zeros_like(lag))
        K, Lp = solver.coeffs(k)
        d0 = (xf - xc)[:, :Dx].norm(dim=1)
        xf, xc = solver.step(xf, out_f, k), solver.step(xc, used, k)
        d1 = (xf - xc)[:, :Dx].norm(dim=1)
        rhs = K * d0 + Lp * e
        loc_v[k] = (d1 > rhs * (1 + RTOL) + ATOL).cpu()
        loc_r[k] = (d1 / rhs.clamp_min(1e-300)).float().cpu()
        run = K * run + Lp * e
        run_v[k] = (d1 > run * (1 + RTOL) + ATOL).cpu()
        reused[k] = reuse.cpu()
        active[k] = (d0 > 0).cpu()
    return xf, xc, b_paper, gamma * run, loc_v, run_v, reused, active, loc_r


def q(x, p):
    return torch.quantile(x.float(), torch.tensor(p)).item() if x.numel() else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--e20", default=None, help="E20 results.json (default: <ckpt dir>/e20/results.json)")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="default: <ckpt dir>/e20/stepwise.json")
    p.add_argument("--double", action="store_true", help="float64 model and states (no rounding false positives)")
    args = p.parse_args()
    global RTOL, ATOL
    if args.double:
        RTOL, ATOL = 1e-9, 1e-14

    e20 = json.load(open(args.e20 or Path(args.ckpt).parent / "e20" / "results.json"))
    a = e20["args"]
    seed_all(a["seed"])
    dev = get_device(args.device)
    task = load_task(args.ckpt, dev)
    cfg = torch.load(args.ckpt, map_location="cpu")["cfg"]
    T = cfg.get("T", 100)
    gamma = 1 / math.sqrt(task.H)
    Dx = task.Dx or task.D
    x_all = task.noise(args.n, dev)
    if args.double:
        task.model.double(); x_all = x_all.double()
    out = {"model": e20["model"], "family": e20["family"], "forbid": a["forbid"], "n": args.n, "rows": []}
    for row in e20["rows"]:
        kind, eta = row["sampler"], row["eta"]
        solver = make_solver(kind, T, task.Dx, noise_seed=1)
        L = sensitivity_weights(solver).tolist()
        mcfg = MuninnConfig(eta=0.0, alpha=a["alpha"], forbid_prefix=a["forbid"], forbid_suffix=a["forbid"],
                            max_lag=a["max_lag"], gamma=gamma)
        cacheable = set(cache_steps(T, mcfg))
        acc = {k: [] for k in ("final", "chk", "loc", "run", "reu", "act", "lr")}
        for s in range(0, args.n, args.chunk):
            x0 = x_all[s:s + args.chunk]
            xf, xc, bp, br, lv, rv, ru, ac, lr = oracle_steps(model=task.model, solver=solver, x0=x0, eta=eta, L=L,
                                                          gamma=gamma, cacheable=cacheable,
                                                          max_lag=a["max_lag"], Dx=Dx)
            d = task.dist(xf, xc)
            acc["final"].append((d <= bp + 1e-7).cpu())
            acc["chk"].append(((br - bp).abs() / bp.clamp_min(1e-12)).cpu())
            for k_, v in (("loc", lv), ("run", rv), ("reu", ru), ("act", ac), ("lr", lr)):
                acc[k_].append(v)
        final = torch.cat(acc["final"])
        lv, rv, ru, ac, lr = (torch.cat(acc[k_], dim=1) for k_ in ("loc", "run", "reu", "act", "lr"))
        big1, big10 = (lr > 1.01) & ac, (lr > 1.10) & ac
        rec_act = ac & ~ru                                     # recompute steps once the chains differ
        reu_act = ac & ru                                      # reuse steps once the chains differ
        nloc, nrun, nact = lv.sum(0), rv.sum(0), ac.sum(0)
        r = {
            "sampler": kind, "reuse_target": row["reuse_target"], "eta": eta,
            "reuse_mean": ru.float().sum(0).mean().item(),
            "final_holds": final.float().mean().item(), "final_holds_e20": row["oracle"]["holds_paper"]["frac"],
            "unrolled_vs_paper_max_rel": torch.cat(acc["chk"]).max().item(),
            "active_steps_mean": nact.float().mean().item(),
            "local": {"samples_with_any": (nloc > 0).float().mean().item(),
                      "steps_per_sample_mean": nloc.float().mean().item(),
                      "steps_per_sample_median": q(nloc, 0.5), "steps_per_sample_p90": q(nloc, 0.9),
                      "share_of_active_steps": (lv & ac).sum().item() / max(ac.sum().item(), 1),
                      "share_recompute_steps": (lv & rec_act).sum().item() / max(rec_act.sum().item(), 1),
                      "share_reuse_steps": (lv & reu_act).sum().item() / max(reu_act.sum().item(), 1),
                      "excess_1pct": {"samples_with_any": (big1.sum(0) > 0).float().mean().item(),
                                      "steps_per_sample_mean": big1.sum(0).float().mean().item(),
                                      "steps_per_sample_median": q(big1.sum(0), 0.5),
                                      "share_recompute_steps": (big1 & rec_act).sum().item() / max(rec_act.sum().item(), 1),
                                      "share_reuse_steps": (big1 & reu_act).sum().item() / max(reu_act.sum().item(), 1)},
                      "excess_10pct": {"samples_with_any": (big10.sum(0) > 0).float().mean().item(),
                                       "steps_per_sample_mean": big10.sum(0).float().mean().item(),
                                       "steps_per_sample_median": q(big10.sum(0), 0.5)},
                      "max_ratio_median": q(torch.where(ac, lr, torch.zeros_like(lr)).max(0).values, 0.5)},
            "running": {"samples_with_any": (nrun > 0).float().mean().item(),
                        "steps_per_sample_mean": nrun.float().mean().item(),
                        "steps_per_sample_median": q(nrun, 0.5), "steps_per_sample_p90": q(nrun, 0.9),
                        "share_of_active_steps": (rv & ac).sum().item() / max(ac.sum().item(), 1),
                        "final_ok_but_broken_before": ((nrun > 0) & final).float().mean().item()},
        }
        out["rows"].append(r)
        lo, ro = r["local"], r["running"]
        print(f"[{e20['model']} {kind} reuse {row['reuse_target']:.0%}] reuse {r['reuse_mean']:.1f} | final holds "
              f"{r['final_holds']:.3f} (E20 {r['final_holds_e20']:.3f}) | LOCAL Eq.1: samples {lo['samples_with_any']:.3f}, "
              f"steps/sample mean {lo['steps_per_sample_mean']:.1f} med {lo['steps_per_sample_median']:.0f} "
              f"p90 {lo['steps_per_sample_p90']:.0f} of {r['active_steps_mean']:.1f} active, share recompute "
              f"{lo['share_recompute_steps']:.3f} reuse {lo['share_reuse_steps']:.3f} | RUNNING Eq.95: samples "
              f"{ro['samples_with_any']:.3f}, steps/sample mean {ro['steps_per_sample_mean']:.1f} med "
              f"{ro['steps_per_sample_median']:.0f} p90 {ro['steps_per_sample_p90']:.0f}, final ok but broken before "
              f"{ro['final_ok_but_broken_before']:.3f} | unrolled check {r['unrolled_vs_paper_max_rel']:.1e}", flush=True)
        e1, e10 = lo["excess_1pct"], lo["excess_10pct"]
        print(f"    local excess >1%: samples {e1['samples_with_any']:.3f}, steps/sample mean "
              f"{e1['steps_per_sample_mean']:.1f} med {e1['steps_per_sample_median']:.0f}, share recompute "
              f"{e1['share_recompute_steps']:.3f} reuse {e1['share_reuse_steps']:.3f} | >10%: samples "
              f"{e10['samples_with_any']:.3f}, steps/sample mean {e10['steps_per_sample_mean']:.1f} med "
              f"{e10['steps_per_sample_median']:.0f} | median over samples of the worst step's lhs/rhs "
              f"{lo['max_ratio_median']:.2f}", flush=True)
    out["double"] = args.double
    dst = Path(args.out or Path(args.ckpt).parent / "e20" / "stepwise.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst, "w"), indent=1)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
