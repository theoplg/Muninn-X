"""E21: does a learned G-aware decision rule help under VP + DDPM, the setting where Muninn's certificate holds?

    python scripts/e21_vp_policy.py --ckpt runs/maze2d_umaze/maze_unet_vp/model.pt

One sampler and one caching mechanism for every method: the paper's DDPM-100 update (muninnx.diffusion.ddpm,
condition frozen), and at a cacheable step (forbidden prefix / suffix 5, max lag 10) the noise prediction of
the last computed step is REUSED, exactly as in Muninn. Only the decision rule changes:
  static        reuse at a fixed cadence: compute one step, reuse the next m - 1               (knob m)
  muninn        paper Algorithm 1: c_hat = Gamma L_k U(s), U = split-conformal bound on the probe score,
                first-come budget                                                               (knob: budget)
  plain         reuse iff predicted |c_k| ||e_k|| <= tau          (learned error size, not G-aware)
  gaware        reuse iff predicted ||F_{k+1->N}(x_{k+1} + c_k e_k) - F_{k+1->N}(x_{k+1})|| <= tau
                (learned, G-aware: the TRUE propagated effect of the reuse error on x_N)
  gaware_probe  same, the regressor also sees Muninn's probe score
c_k e_k is the state error of the reuse (c_k = the signed epsilon coefficient of the DDPM step) and F_{k+1->N}
runs the full DDPM sampler from step k+1 with the same sampler noise (non-linearised Proposition 1, as in E20).

1. Training set: "ghost" chains with random reuse decisions (prob. --p-reuse) on separate noise; at every
   cacheable step, per row: features (free signals: time, lag, history of the last three computed noise
   predictions and of x0_hat, log abar, log |c_k|, log L_k; + probe score), and the targets above.
2. One MLP regressor per learned rule (log target), held-out Spearman.
3. Every rule is certified end to end on the final plan: d = ||x_N^full - x_N||_F / sqrt(H) to the full DDPM-100
   chain with the SAME sampler noise (the paired deviation the paper certifies), Bonferroni LTT over each rule's
   knob grid, alpha = delta = 0.05; cost = NFE (+ probe cost per reused step for probe rules).
   Also reported: Muninn under its OWN certificate (budget = eta), to show what its looseness costs.
Sampler noise is a deterministic function of (split, chunk, step), so paired chains match and chunks are
independent (the seed enters the sampler noise too). Writes <ckpt dir>/<--out>/seed<s>/results.json, cal.pt
(calibration distances + regressors), e21.png.
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e10_predictability import Regressor, fit_regressor, spearman  # noqa: E402

from muninnx.baselines.fewsteps import bonferroni_select
from muninnx.cache.bound import sensitivity_weights
from muninnx.cache.calibrate import ConformalUpperBound, collect_calibration_pairs
from muninnx.cache.controller import MuninnConfig, cache_steps
from muninnx.cache.probe import probe_features
from muninnx.cache.score import relative_l1_score
from muninnx.conditioning import FrozenCondSolver
from muninnx.diffusion.ddpm import DDPMSolver
from muninnx.eval.paired import wilson_ci
from muninnx.tasks import load_task
from muninnx.utils.misc import get_device, save_json, seed_all

LEARNED = ("plain", "gaware", "gaware_probe")
PROBE_RULES = ("muninn", "gaware_probe")
SPLIT_SEED = {"ghost": 10, "conf": 20, "cal": 30, "test": 40}
STYLE = {
    "static":       dict(color="#2a78d6", marker="o", ls="-",  label="static cadence (compute 1, reuse m-1)"),
    "muninn":       dict(color="#1baf7a", marker="^", ls="-",  label="Muninn (probe + conformal, budget)"),
    "plain":        dict(color="#888888", marker="x", ls=":",  label="learned |c_k| ||e_k|| (not G-aware)"),
    "gaware":       dict(color="#eb6834", marker="s", ls="-",  label="learned G-aware cost, free signals"),
    "gaware_probe": dict(color="#eda100", marker="D", ls="-",  label="learned G-aware cost, + probe score"),
}
_EPS = 1e-8


def _log(x):
    return torch.log(x + _EPS)


def make_solver(T, Dx, split, chunk, seed=0):
    noise_seed = 1_000_000 * seed + SPLIT_SEED[split] * 1000 + chunk
    return FrozenCondSolver(DDPMSolver(T, "ddpm", noise_seed=noise_seed), Dx)


def features(k, t, lag, H, abar_t, c_k, L_k):
    since = (k - H["k_b"]).float()
    dba = (H["k_b"] - H["k_a"]).float().clamp_min(1)
    slope_ba = (H["e_b"] - H["e_a"]) / dba[:, None]
    rate = slope_ba.norm(dim=1)
    xh_rate = (H["xh_b"] - H["xh_a"]).norm(dim=1) / dba
    dac = (H["k_a"] - H["k_c"]).float().clamp_min(1)
    slope_ac = (H["e_a"] - H["e_c"]) / dac[:, None]
    curv = (slope_ba - slope_ac).norm(dim=1) / ((H["k_b"] - H["k_c"]).float() / 2).clamp_min(1)
    one = torch.ones_like(rate)
    return torch.stack([one * t, lag.float(), since, _log(H["e_b"].norm(dim=1)), _log(rate), _log(xh_rate),
                        _log(curv), _log(since * rate), _log(since ** 2 * curv), one * math.log(abar_t),
                        one * math.log(abs(c_k)), one * math.log(L_k)], dim=1)


@torch.no_grad()
def run_vp(model, solver, x0, Dx, cacheable, max_lag, L, rule=None, need_probe=False, record=None):
    """DDPM chain with reuse of the last computed noise prediction where rule(k, ctx) says so.
    The network is evaluated on every row at every step (only computed rows count as NFE), so a chain that
    never reuses is bit-identical to the full chain. Returns x_N, nfe (B,), n_reuse (B,)."""
    N, B, dev = solver.n_steps, x0.shape[0], x0.device
    base = solver.base
    x = x0
    lag = torch.zeros(B, dtype=torch.long, device=dev)
    nfe, n_reuse = torch.zeros_like(lag), torch.zeros_like(lag)
    zk, ze = torch.zeros(B, dtype=torch.long, device=dev), torch.zeros(B, Dx, device=dev)
    H = {"k_a": zk.clone(), "k_b": zk.clone(), "k_c": zk.clone(), "e_a": ze.clone(), "e_b": ze.clone(),
         "e_c": ze.clone(), "xh_a": ze.clone(), "xh_b": ze.clone()}
    F_b, state = None, {}
    for k in range(N):
        t = solver.t(k)
        out = model(x, t)
        eps = out[:, :Dx]
        F_k = probe_features(model, x, t) if need_probe else None
        reuse = torch.zeros(B, dtype=torch.bool, device=dev)
        abar_t = float(base.abar[base.T - k])
        if k in cacheable:
            ctx = {"k": k, "lag": lag, "state": state, "B": B,
                   "feats": features(k, t, lag, H, abar_t, base.eps_coef(k), L[k])}
            if need_probe:
                ctx["score"] = relative_l1_score(F_k, F_b)
                ctx["feats_probe"] = torch.cat([ctx["feats"], _log(ctx["score"])[:, None]], dim=1)
            if record is not None:
                record(k, ctx, x, out, H["e_b"])
            if rule is not None:
                reuse = rule(k, ctx) & (lag < max_lag)
        used = out.clone()
        used[:, :Dx] = torch.where(reuse[:, None], H["e_b"], eps)
        x_next = solver.step(x, used, k)
        rec = ~reuse
        r1 = rec[:, None]
        xh = (x[:, :Dx] - math.sqrt(1 - abar_t) * eps) / math.sqrt(abar_t)
        kk = torch.full_like(lag, k)
        for a, b in (("c", "a"), ("a", "b")):                    # c <- a <- b on computed rows
            H[f"k_{a}"] = torch.where(rec, H[f"k_{b}"], H[f"k_{a}"])
            H[f"e_{a}"] = torch.where(r1, H[f"e_{b}"], H[f"e_{a}"])
        H["xh_a"] = torch.where(r1, H["xh_b"], H["xh_a"])
        H["k_b"], H["e_b"], H["xh_b"] = (torch.where(rec, kk, H["k_b"]), torch.where(r1, eps, H["e_b"]),
                                         torch.where(r1, xh, H["xh_b"]))
        if need_probe:
            F_b = F_k.clone() if F_b is None else torch.where(r1, F_k, F_b)
        nfe += rec.long()
        n_reuse += reuse.long()
        lag = torch.where(rec, torch.zeros_like(lag), lag + 1)
        x = x_next
    return x, nfe, n_reuse


@torch.no_grad()
def propagate_terms(model, solver, injected, B, Dx, chunk=4000):
    """injected[k] = (w, x_next) for the injection steps (all B rows), else None. Returns (n_inj, B) norms of
    F_{k+1->N}(x_next + w) - F_{k+1->N}(x_next), full DDPM sampler with each row's own sampler noise."""
    base = solver.base
    Z, n_blocks = None, 0
    orig = base.noise
    for k in range(solver.n_steps):
        if Z is not None:
            owner = torch.arange(Z.shape[0] // 2, device=Z.device) % B
            rows = orig(torch.empty(B, Dx, device=Z.device), k)[owner.repeat(2)]
            out = torch.empty_like(Z)
            for s in range(0, Z.shape[0], chunk):
                sl = slice(s, s + chunk)
                base.noise = lambda x, j, r=rows[sl]: r
                out[sl] = solver.step(Z[sl], model(Z[sl], solver.t(k)), k)
            base.noise = orig
            Z = out
        if injected[k] is not None:
            w, xn = injected[k]
            if Z is None:
                Z = torch.cat([xn + w, xn])
            else:
                n = Z.shape[0] // 2
                Z = torch.cat([Z[:n], xn + w, Z[n:], xn])
            n_blocks += 1
    n = Z.shape[0] // 2
    return (Z[:n, :Dx] - Z[n:, :Dx]).norm(dim=1).view(n_blocks, B)


def threshold_rule(reg, key, log_tau):
    return lambda k, ctx: reg(ctx[key]) <= log_tau


def static_rule(m):
    return lambda k, ctx: ctx["lag"] < m - 1


def muninn_rule(bound, L, gamma, eta, max_lag):
    def rule(k, ctx):
        st = ctx["state"]
        if "budget" not in st:
            st["budget"] = torch.full((ctx["B"],), float(eta), device=ctx["lag"].device)
        c = gamma * L[k] * bound(ctx["score"]).to(st["budget"])
        reuse = (c <= st["budget"]) & (ctx["lag"] < max_lag)
        st["budget"] = torch.where(reuse, st["budget"] - c, st["budget"])
        return reuse
    return rule


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n-ghost", type=int, default=2000)
    p.add_argument("--n-conf", type=int, default=2000, help="chains for Muninn's conformal bound")
    p.add_argument("--n-cal", type=int, default=4000)
    p.add_argument("--n-test", type=int, default=20000)
    p.add_argument("--chunk", type=int, default=2000)
    p.add_argument("--ghost-chunk", type=int, default=1000)
    p.add_argument("--p-reuse", type=float, default=0.7)
    p.add_argument("--etas", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    p.add_argument("--n-tau", type=int, default=25)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--max-lag", type=int, default=10)
    p.add_argument("--forbid", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reuse-cal", action="store_true", help="load calibration from e21/cal.pt, redo selection")
    p.add_argument("--out", default="e21", help="results go to <ckpt dir>/<out>/seed<seed>")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    torch.backends.cudnn.allow_tf32 = False      # finite-difference-like propagation needs full fp32
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_all(args.seed)
    dev = get_device(args.device)
    task = load_task(args.ckpt, dev)
    model, Dx = task.model, task.Dx or task.D
    cfg = torch.load(args.ckpt, map_location="cpu")["cfg"]
    assert cfg.get("objective") == "ddpm", "E21 needs a VP (epsilon-prediction) checkpoint"
    T = cfg.get("T", 100)
    gamma = 1 / math.sqrt(task.H)
    mcfg = MuninnConfig(eta=0.0, alpha=args.alpha, forbid_prefix=args.forbid, forbid_suffix=args.forbid,
                        max_lag=args.max_lag, gamma=gamma)
    cacheable = set(cache_steps(T, mcfg))
    L = sensitivity_weights(make_solver(T, Dx, "cal", 0)).tolist()
    c_probe = task.probe_cost()
    out_dir = Path(args.ckpt).parent / args.out / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    x0 = {s: task.noise(n, dev, generator=gen) for s, n in
          (("ghost", args.n_ghost), ("conf", args.n_conf), ("cal", args.n_cal), ("test", args.n_test))}
    print(f"{task.name}: DDPM-{T}, D = {task.D}, |T_cache| = {len(cacheable)}, probe cost {c_probe:.3f}", flush=True)

    def chunks(split, size=None):
        size = size or args.chunk
        for i, s in enumerate(range(0, x0[split].shape[0], size)):
            yield make_solver(T, Dx, split, i, args.seed), x0[split][s:s + size]

    # ---- Muninn's conformal bound (paper Sec. IV-C) ----
    conf_solver, conf_x = next(chunks("conf", args.n_conf))
    pairs = collect_calibration_pairs(model, conf_solver, conf_x, sorted(cacheable), max_lag=args.max_lag)
    bound = ConformalUpperBound().fit(pairs["s"], pairs["eps"], args.alpha / len(cacheable), seed=args.seed)
    del pairs

    if args.reuse_cal:
        saved = torch.load(out_dir / "cal.pt", map_location=dev)
        regs = {}
        for m in LEARNED:
            regs[m] = Regressor(saved["reg_in"][m]).to(dev)
            regs[m].load_state_dict(saved["regs"][m])
            regs[m].eval()
        configs, d_cal, cost_cal, quality, amp = (saved[k] for k in ("configs", "d_cal", "cost_cal", "quality", "amp"))
    else:
        # ---- 1. training set from ghost chains ----
        feats, feats_p, t_e, t_plain, t_g, ks = [], [], [], [], [], []
        g_rand = torch.Generator(device=dev).manual_seed(args.seed + 1)
        for solver, xg in chunks("ghost", args.ghost_chunk):
            injected = [None] * T

            def record(k, ctx, x, out, cache, solver=solver, injected=injected):
                eps = out[:, :Dx]
                c_k = solver.base.eps_coef(k)
                w = torch.zeros_like(x)
                w[:, :Dx] = c_k * (cache - eps)                    # state error if this step reuses
                injected[k] = (w, solver.step(x, out, k))
                e = (eps - cache).norm(dim=1)
                feats.append(ctx["feats"]); feats_p.append(ctx["feats_probe"])
                t_e.append(_log(e)); t_plain.append(_log(abs(c_k) * e))
                ks.append(torch.full_like(e, k))

            rand_rule = lambda k, ctx: torch.rand(ctx["B"], device=dev, generator=g_rand) < args.p_reuse
            run_vp(model, solver, xg, Dx, cacheable, args.max_lag, L, rule=rand_rule, need_probe=True, record=record)
            t_g.append(_log(propagate_terms(model, solver, injected, xg.shape[0], Dx)).flatten())
            del injected
            print(f"  ghost chunk done ({sum(x.numel() for x in t_g)} rows)", flush=True)
        X = {"plain": torch.cat(feats), "gaware": torch.cat(feats), "gaware_probe": torch.cat(feats_p)}
        # record() appends per step in k order within a chunk, propagate_terms is (step, row): same order
        y_g, y_plain, y_e, kk = torch.cat(t_g), torch.cat(t_plain), torch.cat(t_e), torch.cat(ks)
        y_paper = _log(gamma * torch.tensor(L, device=dev)[kk.long()] * y_e.exp())    # Gamma L_k ||e_k||
        Y = {"plain": y_plain, "gaware": y_g, "gaware_probe": y_g}
        n_rows = y_g.numel()
        amp = (y_g - y_plain).exp()                                                     # propagated / |c_k| ||e||
        amp_paper = (_log(gamma * y_g.exp()) - y_paper).exp()                           # Gamma prop / Gamma L ||e||
        q = torch.tensor([0.5, 0.99], device=dev)
        amp = {"prop_over_step_error": dict(zip(["median", "p99"], torch.quantile(amp, q).tolist())),
               "prop_over_paper_weight": dict(zip(["median", "p99"], torch.quantile(amp_paper, q).tolist()))}
        print(f"training rows: {n_rows} | propagated / |c_k| ||e||: median {amp['prop_over_step_error']['median']:.3f}, "
              f"p99 {amp['prop_over_step_error']['p99']:.3f} | propagated / paper weight: median "
              f"{amp['prop_over_paper_weight']['median']:.3f}, p99 {amp['prop_over_paper_weight']['p99']:.3f}", flush=True)
        perm = torch.randperm(n_rows, device=dev)
        tr, ho = perm[: int(0.8 * n_rows)], perm[int(0.8 * n_rows):]

        # ---- 2. regressors ----
        regs, quality = {}, {"_targets": {"spearman_G_vs_plain": spearman(y_g[ho], y_plain[ho]),
                                          "spearman_G_vs_paper": spearman(y_g[ho], y_paper[ho])}}
        for m in LEARNED:
            regs[m] = fit_regressor(X[m][tr], Y[m][tr], seed=args.seed)
            with torch.no_grad():
                pred = regs[m](X[m][ho])
            quality[m] = {"spearman_target": spearman(pred, Y[m][ho]), "spearman_true_G": spearman(pred, y_g[ho]),
                          "rmse_log": (pred - Y[m][ho]).pow(2).mean().sqrt().item()}
            print(f"  {m:13s} Spearman(pred, target) {quality[m]['spearman_target']:.3f} | vs true G-cost "
                  f"{quality[m]['spearman_true_G']:.3f} | RMSE log {quality[m]['rmse_log']:.2f}", flush=True)
        print(f"  true G-cost vs |c_k| ||e||: {quality['_targets']['spearman_G_vs_plain']:.3f} | vs paper "
              f"Gamma L_k ||e||: {quality['_targets']['spearman_G_vs_paper']:.3f}", flush=True)

        # ---- knob grids ----
        configs = {"static": list(range(1, args.max_lag + 2)),
                   "muninn": [0.0] + torch.logspace(-1.5, 4, 23).tolist()}
        for m in LEARNED:
            with torch.no_grad():
                pr = regs[m](X[m][tr[:200000]])
            configs[m] = [-math.inf] + torch.quantile(pr, torch.linspace(0, 1, args.n_tau, device=dev)).tolist()
        del X, Y, feats, feats_p

        # ---- 3a. calibration distances for every knob ----
        d_cal, cost_cal = {}, {}
        ref_cal = [run_vp(model, s, x, Dx, cacheable, args.max_lag, L)[0] for s, x in chunks("cal")]
        for m, params in configs.items():
            d_cal[m], cost_cal[m] = [], []
            for prm in params:
                d, c = run_method(m, prm, "cal", chunks, ref_cal, model, Dx, cacheable, args, L, regs, bound,
                                  gamma, c_probe, task)
                d_cal[m].append(d.cpu()); cost_cal[m].append(c)
            print(f"calibrated {m}: cost {min(cost_cal[m]):.1f} .. {max(cost_cal[m]):.1f}", flush=True)
        torch.save({"configs": configs, "d_cal": d_cal, "cost_cal": cost_cal, "quality": quality, "amp": amp,
                    "regs": {m: r.state_dict() for m, r in regs.items()},
                    "reg_in": {m: r.mu.numel() for m, r in regs.items()}}, out_dir / "cal.pt")

    # ---- 3b. certified selection + test ----
    ref_test = [run_vp(model, s, x, Dx, cacheable, args.max_lag, L)[0] for s, x in chunks("test")]
    rows, cache = [], {}
    for eta in args.etas:
        line = f"eta={eta:<5}"
        for m, params in configs.items():
            i = bonferroni_select(d_cal[m], cost_cal[m], eta, args.alpha, args.delta)
            row = {"eta": eta, "method": m, "param": None if i is None else params[i]}
            if i is not None:
                if (m, i) not in cache:
                    cache[(m, i)] = run_method(m, params[i], "test", chunks, ref_test, model, Dx, cacheable, args, L,
                                               regs, bound, gamma, c_probe, task)
                d, cost = cache[(m, i)]
                kv = int((d > eta).sum())
                row.update(cost=cost, p_viol=kv / d.numel(), p_viol_ci=list(wilson_ci(kv, d.numel())),
                           E_d=d.mean().item())
            rows.append(row)
            line += f" | {m}: " + ("inf" if i is None else f"{row['cost']:5.1f} (pv {row['p_viol']:.3f})")
        # Muninn under its own certificate: budget = eta
        d, cost = run_method("muninn", eta, "test", chunks, ref_test, model, Dx, cacheable, args, L, regs, bound,
                             gamma, c_probe, task)
        k = int((d > eta).sum())
        rows.append({"eta": eta, "method": "muninn_own", "param": eta, "cost": cost, "p_viol": k / d.numel(),
                     "p_viol_ci": list(wilson_ci(k, d.numel())), "E_d": d.mean().item()})
        print(line + f" | muninn (own cert.): {cost:5.1f} (pv {k / d.numel():.4f})", flush=True)

    save_json({"args": vars(args), "probe_cost": c_probe, "quality": quality, "amplification": amp,
               "results": rows}, out_dir / "results.json")
    plot(rows, args, task, out_dir / "e21.png")
    print(f"wrote {out_dir / 'results.json'} and {out_dir / 'e21.png'}")


def run_method(m, prm, split, chunks, refs, model, Dx, cacheable, args, L, regs, bound, gamma, c_probe, task):
    """Mean cost and per-sample distances to the paired full chains for one rule + knob value."""
    D, C = [], []
    for (solver, x), ref in zip(chunks(split), refs):
        if m == "static":
            rule, probe = static_rule(prm), False
        elif m == "muninn":
            rule, probe = muninn_rule(bound, L, gamma, prm, args.max_lag), True
        else:
            rule = threshold_rule(regs[m], "feats_probe" if m == "gaware_probe" else "feats", prm)
            probe = m == "gaware_probe"
        xN, nfe, nr = run_vp(model, solver, x, Dx, cacheable, args.max_lag, L, rule=rule, need_probe=probe)
        D.append(task.dist(ref, xN))
        C.append(nfe.float() + (c_probe * nr.float() if m in PROBE_RULES else 0.0))
    return torch.cat(D), torch.cat(C).mean().item()


def plot(rows, args, task, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for m, st in {**STYLE, "muninn_own": dict(color="#1baf7a", marker="^", ls="--",
                                              label="Muninn, own certificate (budget = eta)")}.items():
        pts = sorted((r for r in rows if r["method"] == m and r.get("cost") is not None), key=lambda r: r["eta"])
        ax.plot([r["eta"] for r in pts], [r["cost"] for r in pts], lw=2, ms=6, **st)
    ax.set_xscale("log")
    ax.set_xlabel(f"tolerance η  (certified: P(d > η) ≤ {args.alpha}, LTT + Bonferroni)")
    ax.set_ylabel("mean cost (NFE + probe), lower is better")
    ax.set_title(f"{task.name}, DDPM-100: decision rules under the same certificate", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, which="both", axis="y", color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
