"""E20: audit of Muninn's per-sample certificate, one protocol for every model and sampler.

    python scripts/e20_certificate_audit.py --ckpt runs/maze2d_umaze/maze_unet_cond/model.pt     # FM: Euler
    python scripts/e20_certificate_audit.py --ckpt runs/maze2d_umaze/maze_unet_vp/model.pt       # VP: DDPM, DDIM

The sampler family follows the checkpoint: flow-matching velocity models are sampled with Euler (N = 100),
VP epsilon-models with the paper's DDPM and DDIM updates (T steps, their K_t, L'_t; muninnx.diffusion.ddpm).
Conditional maze models keep the condition frozen (muninnx.conditioning.FrozenCondSolver).

For each sampler, at matched caching levels (the oracle reuses a fraction r of the N steps on average; the
budget eta_r giving that level is found by bisection, since eta means different things for different samplers):

1. Oracle Muninn = Algorithm 1 of the paper with the TRUE reuse error instead of the probe estimate:
   e_k = out(x~_k) - u~_k at the cached state (the paper's definition), reuse iff Gamma L_k ||e_k|| <= budget,
   max lag 10, forbidden prefix / suffix 5, paired with the full chain (same noise, same sampler noise). Per sample:
     d        = d(x_N^full, x~_N)                                   (paper metric: ||.||_F / sqrt(H))
     B_paper  = Gamma sum_k L_k ||e_k||          L_k = L'_k prod_{j>k} K_j      (the paper's certificate, Eq. 1)
     B_exact  = Gamma sum_k ||F_{k+1->N}(x~_{k+1} + c_k e_k) - F_{k+1->N}(x~_{k+1})||   (Proposition 1, exact)
   where c_k e_k is the state error injected at step k (Euler: c_k = h) and F_{k+1->N} runs the full sampler from
   step k+1 (network at every step, same sampler noise): the true, non-linearised propagation of that error.
   The terms sum to Delta_N exactly (telescoping; checked), so d <= B_exact always. Reported: fraction of samples
   with d <= B_paper (Wilson 95% CI), median / 99th percentile of d / B_paper, and B_exact / B_paper (true
   propagation over the paper's weights: > 1 the paper under-counts, < 1 it has slack).
2. Real Muninn (probe + split-conformal U(s) at level alpha / |T_cache|, the paper's weights, budget eta_r):
   failure rate P(d > eta_r) on fresh test samples vs the promised alpha, with its NFE.
Writes <ckpt dir>/e20/results.json, or --out. The paper forbids reuse in the first and last ceil(0.1 T) = 10 steps
(appendix Eq. 87); the default here is 5 (our controller since E0); --forbid 10 --out <ckpt dir>/e20_forbid10/results.json
reproduces the paper's setting.
"""
import argparse
import math
from pathlib import Path

import torch

from muninnx.cache.bound import sensitivity_weights
from muninnx.cache.calibrate import ConformalUpperBound, collect_calibration_pairs
from muninnx.cache.controller import MuninnConfig, cache_steps, muninn_sample
from muninnx.conditioning import FrozenCondSolver
from muninnx.diffusion.ddpm import DDPMSolver
from muninnx.eval.paired import wilson_ci
from muninnx.sampling import sample_full
from muninnx.solvers.euler import EulerSolver
from muninnx.tasks import load_task
from muninnx.utils.misc import get_device, save_json, seed_all



def make_solver(kind, T, Dx, noise_seed):
    base = EulerSolver(T) if kind == "euler" else DDPMSolver(T, kind, noise_seed=noise_seed)
    return FrozenCondSolver(base, Dx) if Dx is not None else base


def eps_coef(solver, k):
    """Signed coefficient c_k of the network output in the step (Euler: h)."""
    return solver.eps_coef(k) if hasattr(solver, "eps_coef") else solver.dt(k)


@torch.no_grad()
def oracle(model, solver, x0, eta, L, gamma, cacheable, max_lag, keep=False):
    """Oracle Muninn paired with the full chain. Returns the two end states, B_paper and the reuse count per
    sample, and (keep=True) for every reuse step k: the samples, the injected state error w = c_k e_k and the
    cached state x~_{k+1} right after the step."""
    N, B, dev = solver.n_steps, x0.shape[0], x0.device
    xf, xc, cache = x0, x0, None
    budget = torch.full((B,), float(eta), device=dev)
    lag = torch.zeros(B, dtype=torch.long, device=dev)
    b_paper = torch.zeros(B, device=dev)
    n_reuse = torch.zeros(B, device=dev)
    injected = []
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
        e = out_c - used                                   # the paper's e_k (at the cached state); 0 if recomputed
        b_paper += gamma * L[k] * e.norm(dim=1)
        cache = used
        budget = torch.where(reuse, budget - cost, budget)
        lag = torch.where(reuse, lag + 1, torch.zeros_like(lag))
        n_reuse += reuse.float()
        xf, xc = solver.step(xf, out_f, k), solver.step(xc, used, k)
        if keep:
            idx = reuse.nonzero().squeeze(1)
            injected.append((idx, eps_coef(solver, k) * e[idx], xc[idx]))
    return xf, xc, b_paper, n_reuse, injected


@torch.no_grad()
def propagate_exact(model, solver, injected, B, d_plan, chunk=4000):
    """Exact per-step contributions to the final gap (Proposition 1 without linearisation):
        Delta_N = sum_k [ F_{k+1->N}(x~_{k+1} + c_k e_k) - F_{k+1->N}(x~_{k+1}) ],
    F_{k+1->N} = the full sampler (network at every step, same sampler noise as the sample's own chain) run from
    step k+1 to N. Returns per sample sum_k ||term_k|| (a bound that holds by the triangle inequality) and the
    vector sum_k term_k (must equal Delta_N: telescoping check)."""
    N = solver.n_steps
    base = getattr(solver, "base", solver)
    Z, owner = None, None                                  # rows: [perturbed; unperturbed] start points

    def advance(Z, owner, j):
        out = torch.empty_like(Z)
        rows = None
        if hasattr(base, "noise"):                         # DDPM: each row gets its own sample's noise
            g = torch.empty(B, d_plan, device=Z.device)
            rows = base.noise(g, j)[owner.repeat(2)]
        orig = getattr(base, "noise", None)
        for s in range(0, Z.shape[0], chunk):
            sl = slice(s, s + chunk)
            if rows is not None:
                base.noise = lambda x, k, r=rows[sl]: r
            out[sl] = solver.step(Z[sl], model(Z[sl], solver.t(j)), j)
        if orig is not None:
            base.noise = orig
        return out

    for k in range(N):
        if Z is not None and Z.shape[0]:
            Z = advance(Z, owner, k)
        idx, w, xnext = injected[k]
        if idx.numel():
            new = torch.cat([xnext + w, xnext])
            if Z is None:
                Z, owner = new, idx.clone()
            else:                                          # keep the [perturbed; unperturbed] block layout
                n = owner.numel()
                Z = torch.cat([Z[:n], new[:idx.numel()], Z[n:], new[idx.numel():]])
                owner = torch.cat([owner, idx])
    dev = injected[0][1].device
    norms = torch.zeros(B, device=dev)
    vec = None
    if Z is not None and Z.shape[0]:
        n = owner.numel()
        term = Z[:n] - Z[n:]
        norms.index_add_(0, owner, term.norm(dim=1))
        vec = torch.zeros(B, term.shape[1], device=dev).index_add_(0, owner, term)
    return norms, vec


def find_eta(model, solver, x0, target, L, gamma, cacheable, max_lag, iters=22):
    """Budget eta giving a mean reuse count of `target` steps (bisection in log space)."""
    lo, hi = -12.0, 12.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        n = oracle(model, solver, x0, 10 ** mid, L, gamma, cacheable, max_lag)[3].mean().item()
        lo, hi = (mid, hi) if n < target else (lo, mid)
    return 10 ** ((lo + hi) / 2)


def frac(mask):
    k, n = int(mask.sum()), mask.numel()
    return {"frac": k / n, "ci": list(wilson_ci(k, n))}


def ratio_stats(d, b):
    m = b > 0
    r = (d[m] / b[m]).float()
    q = torch.quantile(r, torch.tensor([0.5, 0.99], device=r.device)) if r.numel() else torch.zeros(2)
    return {"median": q[0].item(), "p99": q[1].item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--samplers", nargs="+", default=None, help="default: euler (FM) or ddpm ddim (VP)")
    p.add_argument("--reuse", type=float, nargs="+", default=[0.25, 0.5], help="matched oracle reuse fractions")
    p.add_argument("--n-oracle", type=int, default=20000)
    p.add_argument("--n-bisect", type=int, default=1000)
    p.add_argument("--n-fit", type=int, default=2000)
    p.add_argument("--n-test", type=int, default=50000)
    p.add_argument("--chunk", type=int, default=2000, help="oracle samples processed together")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--max-lag", type=int, default=10)
    p.add_argument("--forbid", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="default: <ckpt dir>/e20/results.json")
    args = p.parse_args()

    torch.backends.cudnn.allow_tf32 = False      # finite-difference JVPs need full fp32
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_all(args.seed)
    dev = get_device(args.device)
    task = load_task(args.ckpt, dev)
    model = task.model
    cfg = torch.load(args.ckpt, map_location="cpu")["cfg"]
    vp = cfg.get("objective") == "ddpm" or "T" in cfg and "arch" not in cfg
    T = cfg.get("T", 100)
    samplers = args.samplers or (["ddpm", "ddim"] if vp else ["euler"])
    gamma = 1 / math.sqrt(task.H)
    print(f"{task.name}: {'VP' if vp else 'FM'} model, samplers {samplers}, N = {T}, Gamma = {gamma:.4f}", flush=True)
    x = {s: task.noise(n, dev) for s, n in (("oracle", args.n_oracle), ("fit", args.n_fit), ("test", args.n_test))}
    res = {"args": vars(args), "model": task.name, "family": "VP" if vp else "FM", "rows": []}

    for kind in samplers:
        solver = make_solver(kind, T, task.Dx, noise_seed=1)
        L = sensitivity_weights(solver).tolist()
        mcfg = MuninnConfig(eta=0.0, alpha=args.alpha, forbid_prefix=args.forbid, forbid_suffix=args.forbid,
                            max_lag=args.max_lag, gamma=gamma)
        cacheable = set(cache_steps(T, mcfg))
        # real Muninn: probe + split-conformal bound, fitted once per sampler
        pairs = collect_calibration_pairs(model, make_solver(kind, T, task.Dx, noise_seed=2), x["fit"],
                                          sorted(cacheable), max_lag=args.max_lag)
        bound = ConformalUpperBound().fit(pairs["s"], pairs["eps"], args.alpha / len(cacheable), seed=args.seed)
        test_solver = make_solver(kind, T, task.Dx, noise_seed=3)
        x_full_test = sample_full(model, test_solver, x["test"])

        for r in args.reuse:
            eta = find_eta(model, solver, x["oracle"][: args.n_bisect], r * T, L, gamma, cacheable, args.max_lag)
            D, BP, BX, NR, RES = [], [], [], [], []
            for s in range(0, args.n_oracle, args.chunk):
                x0 = x["oracle"][s:s + args.chunk]
                xf, xc, bp, nr, inj = oracle(model, solver, x0, eta, L, gamma, cacheable, args.max_lag, keep=True)
                bx, vec = propagate_exact(model, solver, inj, x0.shape[0], task.Dx or task.D)
                delta = xf - xc
                D.append(task.dist(xf, xc)); BP.append(bp); BX.append(gamma * bx); NR.append(nr)
                if vec is not None:
                    RES.append((delta - vec).norm(dim=1) / delta.norm(dim=1).clamp_min(1e-12))
                del inj
            d, bp, bx, nr = map(torch.cat, (D, BP, BX, NR))
            tele = torch.cat(RES) if RES else torch.zeros(1, device=dev)
            prop = bx[bp > 0] / bp[bp > 0]                     # true propagation / the paper's weights
            # real Muninn at the same budget
            xm, info = muninn_sample(model, test_solver, x["test"], bound, MuninnConfig(**{**mcfg.__dict__, "eta": eta}))
            dm = task.dist(x_full_test, xm)
            q = torch.tensor([0.5, 0.99], device=dev)
            row = {"sampler": kind, "reuse_target": r, "eta": eta, "n_oracle": int(d.numel()),
                   "oracle": {"reuse_mean": nr.mean().item(), "d_mean": d.mean().item(),
                              "holds_paper": frac(d <= bp + 1e-7), "ratio_paper": ratio_stats(d, bp),
                              "holds_exact": frac(d <= bx * (1 + 1e-4) + 1e-7),
                              "propagation_over_paper": dict(zip(["median", "p99"], torch.quantile(prop, q).tolist())),
                              "telescoping_residual_max": tele.max().item()},
                   "muninn": {"nfe": info["nfe"].float().mean().item(), **frac(dm > eta)}}
            res["rows"].append(row)
            o, m = row["oracle"], row["muninn"]
            print(f"[{kind} | reuse {r:.0%}] eta {eta:.3g} | oracle reuse {o['reuse_mean']:.1f} | "
                  f"d <= paper bound {o['holds_paper']['frac']:.3f} [{o['holds_paper']['ci'][0]:.3f}, "
                  f"{o['holds_paper']['ci'][1]:.3f}] | d/bound median {o['ratio_paper']['median']:.2f} p99 "
                  f"{o['ratio_paper']['p99']:.2f} | true propagation / paper weights median "
                  f"{o['propagation_over_paper']['median']:.2f} p99 {o['propagation_over_paper']['p99']:.2f} | "
                  f"exact bound holds {o['holds_exact']['frac']:.4f} (telescoping residual "
                  f"{o['telescoping_residual_max']:.1e}) | real Muninn: NFE {m['nfe']:.1f}, P(d > eta) "
                  f"{m['frac']:.4f} [{m['ci'][0]:.4f}, {m['ci'][1]:.4f}]", flush=True)

    out = Path(args.out or Path(args.ckpt).parent / "e20" / "results.json")
    save_json(res, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
