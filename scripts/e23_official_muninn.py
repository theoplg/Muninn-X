"""E23: Muninn's OFFICIAL code on the U-maze planners of Table 2 (replaces our re-implementation there).

    python scripts/e23_official_muninn.py --ckpt runs/maze2d_umaze/maze_unet_cond/model.pt --seed 0   # FM, Euler-100
    python scripts/e23_official_muninn.py --ckpt runs/maze2d_umaze/maze_unet_vp/model.pt --seed 0     # VP, DDPM-100
    python scripts/e23_official_muninn.py --ckpt ... --mechanics --device cpu                         # quick CPU test

The authors' model-agnostic package (github.com/gokulp01/Muninn, installed with `pip install --no-deps -e <clone>`;
the clone's commit is recorded in the output) runs UNMODIFIED:
  cached_sample_loop  their Algorithm 1: probe score s_i, reuse the last computed output while the certified cost
                      Gamma A_i U_i(s_i) fits in the remaining budget (budget = eta), no cap on consecutive reuses,
                      reuse forbidden in the first / last --forbid steps
  Calibrator          per-step isotonic fit of the reuse error on s + split-conformal quantile at level
                      alpha / |T_cache|, from lag-1 "ghost reuse" pairs of full-compute chains (needs >= 4 / alpha_step
                      pairs per step, hence --n-calib)
This script only supplies
  MuninnXAdapter  our flat conditional planner behind their DiffusionAdapter interface. Their code timestep i (the
                  loop runs i = T-1 .. 0) is our solver step k = T-1-i. FM: our Euler-100 step, alphas_cumprod = 1,
                  so A_i = 1 = the Euler weight; VP: our DDPM-100 update (muninnx.diffusion.ddpm, condition frozen),
                  alphas_cumprod = abar_1 .. abar_T. Probe = our pooled first block (model.probe), as in Table 2.
  E22's data      the same test plans per seed as every other Table 2 column: the RNG calls of e19_policy_maze.py
                  (FM) / e21_vp_policy.py (VP) replayed in the same order, and for VP the same per-chunk sampler
                  noise, so Muninn's chains are paired with E22's full DDPM-100 chains. Calibration plans are fresh
                  (FM: private generator 10000 + seed; VP: next draws of E21's generator, noise split 50).
Reported per eta (budget = eta, i.e. Muninn's own certificate): mean NFE, cost = NFE + probe cost per reused step
(Table 2's accounting for every probe method), P(d > eta) to Muninn's own full chain (FM: Euler-100; VP: DDPM-100,
same noise) and, for FM, to the exact ODE (RK4-400), with Wilson 95% CIs.
Checks first, abort on failure: (1) their full-compute loop reproduces our full chain; (2) their weights equal ours,
Gamma A_i |c_k| = Gamma L_k; (4) their sanity checks: eta = 0 -> T calls and d = 0, eta = inf -> only the
2 * forbid forbidden steps computed. (3) E22's test plans replayed (a stored E22 number recomputed, <= --tol-plans
violating plans apart) is informational unless --require-replay: PyTorch's CUDA generator maps random numbers to
tensor positions according to the GPU's number of multiprocessors, so on another GPU model the same seeds draw other
plans (same sizes, seeds and distribution, not E22's realizations); the check records which case occurred.
Writes <ckpt dir>/<--out>/seed<s>/official.json and calibrator.npz (--check-only: checks.json, no evaluation).
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch

import muninn
from muninn import Calibrator, DiffusionAdapter, cached_sample_loop, ddpm_sensitivity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e21_vp_policy import make_solver as e21_solver, run_vp, static_rule  # noqa: E402  (E22's VP chains)

from muninnx.baselines.fewsteps import sample_rk4
from muninnx.cache.bound import sensitivity_weights
from muninnx.cache.controller import MuninnConfig, cache_steps
from muninnx.conditioning import FrozenCondSolver
from muninnx.diffusion.ddpm import DDPMSolver, X0AsEps
from muninnx.eval.paired import wilson_ci
from muninnx.sampling import sample_full
from muninnx.solvers.euler import EulerSolver
from muninnx.tasks import load_task
from muninnx.utils.misc import get_device, save_json, seed_all

ETAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
CALIB_SPLIT = 50  # VP sampler-noise split id of the calibration chains (E21 uses 10, 20, 30, 40)


class MuninnXAdapter(DiffusionAdapter):
    """A muninnx Task (flat states [plan (Dx), condition]) behind Muninn's interface, for one solver (VP: one
    chunk's sampler noise). ctx = the condition coordinates, (B, D - Dx)."""

    def __init__(self, task, solver, vp):
        self.task, self.solver, self.vp = task, solver, vp
        self.n_timesteps = solver.n_steps
        self.device = next(task.model.parameters()).device
        self.gamma = 1.0 / math.sqrt(task.H)
        self.Dx = task.Dx
        self.x0 = isinstance(task.model, X0AsEps)        # Diffuser-style clean-sample predictor (clipped)

    def step(self, t):
        """Our solver step k of their code timestep t (all rows of a call share it)."""
        return self.n_timesteps - 1 - int(t[0])

    def sample_shape(self, batch_size):
        return (batch_size, self.task.D)

    def alphas_cumprod(self):
        if not self.vp:
            return np.ones(self.n_timesteps)            # K = 1 at every step: A_i = 1, the Euler weight
        return self.solver.base.abar[1:].numpy()         # abar_t of our DDPM step t = i + 1

    @torch.no_grad()
    def probe(self, x, t):
        return self.task.model.probe(x, self.solver.t(self.step(t)))

    @torch.no_grad()
    def compute(self, x, t, ctx):
        f = self.task.model.inner if self.x0 else self.task.model   # x0 model: cache the raw x0 prediction
        return x, f(x, self.solver.t(self.step(t))), None

    def posterior(self, x, model_out, t):
        k = self.step(t)
        if not self.vp:                                  # Euler: deterministic, no noise
            return self.solver.step(x, model_out, k), torch.tensor(float("-inf"), device=x.device, dtype=x.dtype)
        a, b, ab, ab_prev = self.solver.base._coefs(k)   # the DDPM mean of DDPMSolver.step, plan coordinates only
        mean = x.clone()
        if self.x0:                                      # Diffuser: clip x0_hat, then q_posterior mean
            x0 = model_out[:, : self.Dx].clamp(-1.0, 1.0)
            mean[:, : self.Dx] = (b * math.sqrt(ab_prev) / (1 - ab)) * x0 + \
                ((1 - ab_prev) * math.sqrt(a) / (1 - ab)) * x[:, : self.Dx]
        else:
            mean[:, : self.Dx] = (x[:, : self.Dx] - b / math.sqrt(1 - ab) * model_out[:, : self.Dx]) / math.sqrt(a)
        var = b * (1 - ab_prev) / (1 - ab)
        # 0-d float64: their loop's exp(0.5 log_var) is then sigma to double precision and, multiplied with the
        # float32 noise, rounds to the same float32 sigma as DDPMSolver.step (a float32 log_var adds ~1e-7 per step,
        # which the DDPM chain amplifies to ~1e-3)
        return mean, torch.tensor(math.log(var) if var > 0 else float("-inf"), device=x.device, dtype=torch.float64)

    def condition(self, x, ctx):
        x[:, self.Dx:] = ctx
        return x

    def subset(self, ctx, idx):
        return ctx[idx]


class StepNoise:
    """noise_pack['noises'] for their loop: entry i = the sampler noise our solver draws at step k = T-1-i (exactly
    what FrozenCondSolver(DDPMSolver).step adds to the plan coordinates), zeros on the condition coordinates (which
    adapter.condition overwrites); FM: zeros. Generated on demand instead of T tensors up front."""

    def __init__(self, solver, B, task, vp):
        self.solver, self.B, self.D, self.Dx, self.vp = solver, B, task.D, task.Dx, vp
        self.device = next(task.model.parameters()).device

    def __getitem__(self, i):
        z = torch.zeros(self.B, self.D, device=self.device)
        if self.vp:
            k = self.solver.n_steps - 1 - i
            z[:, : self.Dx] = self.solver.base.noise(torch.empty(self.B, self.Dx, device=self.device), k)
        return z


def pack(solver, x0, task, vp):
    return {"x_T": x0, "noises": StepNoise(solver, x0.shape[0], task, vp)}


def run_official(task, solver, x0, vp, **kw):
    """Their loop on the plans x0 (B, D); kw: calibrator / eta / forbid / record / return_info."""
    f = kw.pop("forbid", None)
    if f is not None:
        kw.update(prefix_forbid=f, suffix_forbid=f)
    return cached_sample_loop(MuninnXAdapter(task, solver, vp), x0.shape[0], x0[:, task.Dx:],
                              noise_pack=pack(solver, x0, task, vp), **kw)


def muninn_commit():
    root = Path(muninn.__file__).resolve().parents[1]
    r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def split(x, size):
    return [x[s:s + size] for s in range(0, x.shape[0], size)]


def e22_data(task, dev, vp, seed, a22, n_calib):
    """E22's splits, replayed: the RNG calls of e19_policy_maze.py (FM, global RNG right after load_task and
    probe_cost) / e21_vp_policy.py (VP, private generator) in the same order and sizes (a22 = E22's args)."""
    if vp:
        gen = torch.Generator(device=dev).manual_seed(seed)
        x = {s: task.noise(a22[f"n_{s}"], dev, generator=gen) for s in ("ghost", "conf", "cal", "test")}
        x["calib"] = task.noise(n_calib, dev, generator=gen)
    else:
        x = {s: task.noise(a22[f"n_{s}"], dev) for s in ("fit", "cal", "test")}
        x["calib"] = task.noise(n_calib, dev, generator=torch.Generator(device=dev).manual_seed(10_000 + seed))
    return x


def calib_solver(T, Dx, vp, seed, chunk):
    if not vp:
        return EulerSolver(T)
    return FrozenCondSolver(DDPMSolver(T, "ddpm", noise_seed=1_000_000 * seed + CALIB_SPLIT * 1000 + chunk), Dx)


def test_solver(T, Dx, vp, seed, chunk):
    return e21_solver(T, Dx, "test", chunk, seed) if vp else EulerSolver(T)


def check_parity(task, solver, x0, vp):
    """(1) Their full-compute loop vs our full chain (same plans, same sampler noise)."""
    ours = sample_full(task.model, solver, x0)
    theirs = run_official(task, solver, x0, vp).trajectories
    err = (ours - theirs).abs().max().item()
    return {"max_abs_diff": err, "ok": err < 1e-5}


def check_weights(task, solver, vp):
    """(2) Their Gamma A_i |c_k| (A from alphas_cumprod, c_k the output's coefficient in the update) vs our Gamma L_k."""
    A = ddpm_sensitivity(MuninnXAdapter(task, solver, vp).alphas_cumprod())["A"]
    L = sensitivity_weights(solver).double()
    T = solver.n_steps
    coef = (lambda k: abs(solver.eps_coef(k))) if vp else solver.dt
    rel = float(max(abs(A[T - 1 - k] * coef(k) - L[k].item()) / L[k].item() for k in range(1, T)))
    return {"max_rel_diff": rel, "ok": rel < 1e-5}


def check_replay(task, model, x, refs, vp, seed, a22, e22_rows, args, T, chunk):
    """(3) E22's test plans replayed: recompute a stored E22 number on our test split."""
    n = x["test"].shape[0]
    if not vp:                                           # certified uniform Euler at eta = 0.1 (exact-ODE reference)
        r = next(r for r in e22_rows if r["method"] == "euler" and r["eta"] == 0.1)
        xs = torch.cat([sample_full(model, EulerSolver(int(r["param"])), xc) for xc in split(x["test"], chunk)])
        d = task.dist(torch.cat(refs["exact"]), xs)
        k, cost = int((d > 0.1).sum()), float(r["param"])
        what = f"Euler-{int(r['param'])} at eta = 0.1"
    else:                                                # static cadence (most violating stored row with m >= 2)
        r = max((r for r in e22_rows if r["method"] == "static" and r.get("param") and r["param"] >= 2),
                key=lambda r: r["p_viol"])
        mcfg = MuninnConfig(eta=0.0, alpha=a22["alpha"], forbid_prefix=a22["forbid"], forbid_suffix=a22["forbid"],
                            max_lag=a22["max_lag"], gamma=1 / math.sqrt(task.H))
        cacheable = set(cache_steps(T, mcfg))
        L = sensitivity_weights(e21_solver(T, task.Dx, "cal", 0)).tolist()
        D, C = [], []
        for i, (xc, ref) in enumerate(zip(split(x["test"], a22["chunk"]), refs["full"])):
            xN, nfe, _ = run_vp(model, e21_solver(T, task.Dx, "test", i, seed), xc, task.Dx, cacheable,
                                a22["max_lag"], L, rule=static_rule(int(r["param"])))
            D.append(task.dist(ref, xN)); C.append(nfe.float())
        d = torch.cat(D)
        k, cost = int((d > r["eta"]).sum()), torch.cat(C).mean().item()
        what = f"static m = {int(r['param'])} at eta = {r['eta']}"
    k22 = round(r["p_viol"] * n)
    ok = abs(k - k22) <= args.tol_plans and abs(cost - r["cost"]) < 1e-6
    return {"what": what, "violating_plans": k, "violating_plans_e22": k22, "cost": cost, "cost_e22": r["cost"],
            "ok": ok}


def check_sanity(task, solver, x0, vp, calib, forbid, ref):
    """(4) Their own checks (muninn_test.py), with our calibrator: eta = 0 -> every step computed, d = 0;
    eta = inf -> only the forbidden steps computed."""
    T = solver.n_steps
    r0, i0 = run_official(task, solver, x0, vp, calibrator=calib, eta=0.0, forbid=forbid, return_info=True)
    ri, ii = run_official(task, solver, x0, vp, calibrator=calib, eta=1e9, forbid=forbid, return_info=True)
    out = {"eta0_nfe": float(i0.n_evals.mean()), "eta0_max_d": task.dist(ref, r0.trajectories).max().item(),
           "etainf_nfe_min": float(ii.n_evals.min()), "etainf_nfe_max": float(ii.n_evals.max())}
    out["ok"] = (out["eta0_nfe"] == T and out["eta0_max_d"] < 1e-5
                 and out["etainf_nfe_min"] == out["etainf_nfe_max"] == 2 * forbid)
    return out


def mechanics(task, dev, vp, args, T):
    """Quick test without E22's data (e.g. on CPU): checks (1), (2) and (4) with a synthetic calibrator."""
    x0 = task.noise(args.n_mech, dev, generator=torch.Generator(device=dev).manual_seed(0))
    solver = calib_solver(T, task.Dx, vp, args.seed, 0)
    tables = {i: (np.array([0.0, 10.0]), np.array([1e-3, 1e-3]), 0.0) for i in range(args.forbid, T - args.forbid)}
    x0mode = isinstance(task.model, X0AsEps)
    ref = run_official(task, solver, x0, vp).trajectories if x0mode else sample_full(task.model, solver, x0)
    out = {"parity": check_parity(task, solver, x0, vp), "weights": check_weights(task, solver, vp),
           "sanity": check_sanity(task, solver, x0, vp, Calibrator(tables, {}), args.forbid, ref)}
    print(json.dumps(out, indent=1))
    assert all(v["ok"] for k, v in out.items() if not (k == "parity" and x0mode)), "mechanics check failed"
    print("MECHANICS OK")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--e22", default=None, help="E22 results.json of this seed (default: <ckpt dir>/e22/seed<s>/)")
    p.add_argument("--n-calib", type=int, default=8000, help="calibration plans (Calibrator needs >= 4/alpha_step)")
    p.add_argument("--forbid", type=int, default=5, help="no reuse in the first / last steps (Table 2: 5)")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--etas", type=float, nargs="+", default=ETAS)
    p.add_argument("--n-ref", type=int, default=400, help="RK4 steps of the exact-ODE reference (FM)")
    p.add_argument("--chunk", type=int, default=None, help="plans per batch (VP: E22's chunk, it sets the noise)")
    p.add_argument("--n-check", type=int, default=256, help="plans for the parity / sanity checks")
    p.add_argument("--tol-plans", type=int, default=3)
    p.add_argument("--require-replay", action="store_true", help="abort if E22's test plans are not replayed")
    p.add_argument("--skip-replay", action="store_true", help="no replay check (model without E22 runs; --e22 then "
                   "only gives the protocol: sizes, chunks, seeds)")
    p.add_argument("--check-only", action="store_true", help="checks + calibration only (smoke test)")
    p.add_argument("--mechanics", action="store_true", help="checks (1), (2), (4) on --n-mech plans, no E22 data")
    p.add_argument("--n-mech", type=int, default=8)
    p.add_argument("--out", default="e23")
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    torch.backends.cudnn.allow_tf32 = False              # as in E22: full fp32
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_all(args.seed)
    dev = get_device(args.device)
    task = load_task(args.ckpt, dev)
    model = task.model
    cfg = torch.load(args.ckpt, map_location="cpu")["cfg"]
    vp = cfg.get("objective") in ("ddpm", "ddpm_x0")
    x0mode = cfg.get("objective") == "ddpm_x0"
    # full chain = Muninn's own full-compute loop for the x0 model (same arithmetic as its cached chains; our
    # X0AsEps sampler is the same map in exact arithmetic, and DDPM amplifies float differences)
    full = (lambda s, xc: run_official(task, s, xc, vp).trajectories) if x0mode else \
        (lambda s, xc: sample_full(model, s, xc))
    T = cfg.get("T", 100) if vp else 100
    c_probe = task.probe_cost()
    print(f"{task.name}: {'VP DDPM' if vp else 'FM Euler'}-{T}, D = {task.D}, probe cost {c_probe:.4f}, "
          f"muninn {muninn.__version__} @ {muninn_commit()}", flush=True)
    if args.mechanics:
        return mechanics(task, dev, vp, args, T)

    out_dir = Path(args.ckpt).parent / args.out / f"seed{args.seed}"
    out_file = out_dir / ("checks.json" if args.check_only else "official.json")
    if out_file.exists() and not args.force:
        print(f"{out_file} exists, skipping (--force to redo)")
        return
    e22 = json.load(open(args.e22 or Path(args.ckpt).parent / "e22" / f"seed{args.seed}" / "results.json"))
    a22 = e22["args"]
    assert a22["seed"] == args.seed and (vp or a22["n_steps"] == T)
    chunk = a22["chunk"] if vp else (args.chunk or 5000)
    t0 = time.time()
    x = e22_data(task, dev, vp, args.seed, a22, args.n_calib)

    # ---- references on the test plans (VP: E22's per-chunk sampler noise) ----
    tests = split(x["test"], chunk)
    solvers = [test_solver(T, task.Dx, vp, args.seed, i) for i in range(len(tests))]
    refs = {"full": [full(s, xc) for s, xc in zip(solvers, tests)]}
    if not vp:
        refs["exact"] = [sample_rk4(model, args.n_ref, xc) for xc in tests]
    print(f"references done ({time.time() - t0:.0f} s)", flush=True)

    # ---- checks (1)-(3) ----
    xc0, s0 = tests[0][: args.n_check], test_solver(T, task.Dx, vp, args.seed, 10_000)  # own noise for the check
    checks = {"parity": check_parity(task, s0, xc0, vp), "weights": check_weights(task, s0, vp),
              "replay": {"what": "skipped", "ok": False} if args.skip_replay else
              check_replay(task, model, x, refs, vp, args.seed, a22, e22["results"], args, T, chunk)}
    print(json.dumps(checks), flush=True)

    # ---- calibration: their ghost-reuse records on full-compute chains, their Calibrator ----
    records = []
    for i, xc in enumerate(split(x["calib"], chunk)):
        run_official(task, calib_solver(T, task.Dx, vp, args.seed, i), xc, vp, record=records)
    t_cache = list(range(args.forbid, T - args.forbid))
    calib = Calibrator.fit(records, alpha=args.alpha, t_cache=t_cache, seed=args.seed,
                           meta={"model": task.name, "n_calib": args.n_calib, "forbid": args.forbid})
    del records
    out_dir.mkdir(parents=True, exist_ok=True)
    calib.save(str(out_dir / "calibrator.npz"))
    st = calib.meta["stats"]
    print(f"calibrated on {args.n_calib} plans: alpha_step {calib.meta['alpha_step']:.2e}, pairs per step "
          f"{min(v['n'] for v in st.values())}, q median {np.median([v['q'] for v in st.values()]):.4g} "
          f"({time.time() - t0:.0f} s)", flush=True)

    # ---- check (4) ----
    checks["sanity"] = check_sanity(task, s0, xc0, vp, calib, args.forbid, full(s0, xc0))
    A = ddpm_sensitivity(MuninnXAdapter(task, s0, vp).alphas_cumprod())["A"]
    b_full = float(sum(MuninnXAdapter(task, s0, vp).gamma * A[i] * calib.U(i, np.array([st[i]["s_med"]]))[0]
                       for i in t_cache))
    print(f"B_full (budget to reuse every cacheable step at median scores, their eta_probe) = {b_full:.4g}", flush=True)
    print(json.dumps(checks["sanity"]), flush=True)
    meta = {"args": vars(args), "e22_args": a22, "muninn_version": muninn.__version__, "muninn_commit": muninn_commit(),
            "torch": torch.__version__, "sklearn": sklearn.__version__, "gpu": torch.cuda.get_device_name(dev)
            if dev.type == "cuda" else "cpu", "probe_cost": c_probe, "chunk": chunk, "n_test": x["test"].shape[0],
            "alpha_step": calib.meta["alpha_step"], "t_cache": [t_cache[0], t_cache[-1]], "B_full": b_full,
            "objective": cfg.get("objective"), "checks": checks}
    blocking = [k for k in checks if (k != "replay" or args.require_replay) and not (k == "parity" and x0mode)]
    meta["same_test_plans_as_e22"] = checks["replay"]["ok"]
    if not all(checks[k]["ok"] for k in blocking):
        save_json(meta, out_dir / "checks.json")
        sys.exit(f"CHECK FAILED, see {out_dir / 'checks.json'}")
    if args.check_only:
        save_json(meta, out_file)
        print(f"checks passed, wrote {out_file}")
        return

    # ---- evaluation: budget = eta (their certificate) on E22's test plans ----
    rows = []
    for eta in args.etas:
        nfe, df, de = [], [], []
        for i, (s, xc) in enumerate(zip(solvers, tests)):
            res, info = run_official(task, s, xc, vp, calibrator=calib, eta=eta, forbid=args.forbid,
                                     return_info=True)
            nfe.append(torch.as_tensor(info.n_evals, dtype=torch.float64))
            df.append(task.dist(refs["full"][i], res.trajectories))
            if not vp:
                de.append(task.dist(refs["exact"][i], res.trajectories))
        nfe, df = torch.cat(nfe), torch.cat(df)
        n, kf = df.numel(), int((df > eta).sum())
        row = {"eta": eta, "nfe": nfe.mean().item(), "nfe_min": nfe.min().item(), "nfe_max": nfe.max().item(),
               "cost": (nfe + c_probe * (T - nfe)).mean().item(),
               "p_viol_full": kf / n, "p_viol_full_ci": list(wilson_ci(kf, n)), "E_d_full": df.mean().item()}
        if not vp:
            de = torch.cat(de)
            ke = int((de > eta).sum())
            row.update(p_viol_exact=ke / n, p_viol_exact_ci=list(wilson_ci(ke, n)), E_d_exact=de.mean().item())
        rows.append(row)
        print(f"eta={eta:<6} NFE {row['nfe']:6.2f} (cost {row['cost']:6.2f}) | P(d to full chain > eta) "
              f"{row['p_viol_full']:.4f} [{row['p_viol_full_ci'][0]:.4f}, {row['p_viol_full_ci'][1]:.4f}]"
              + ("" if vp else f" | P(d to exact > eta) {row['p_viol_exact']:.4f}")
              + f" ({time.time() - t0:.0f} s)", flush=True)
    save_json({**meta, "results": rows}, out_file)
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
