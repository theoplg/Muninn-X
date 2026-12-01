"""Table 1 of poster_theo.tex (oracle audit, paper's forbidden zones) as LaTeX rows.

    PYTHONPATH=scripts python scripts/e20_table1.py [--forbid-dir e20_forbid10] [--step-dir e20_forbid10]

One number per cell: the mean over the two oracle reuse levels (25% and 50% of steps reused). Both levels use the same
number of samples, so for "final (1) holds" this is exactly the pooled rate; the step share (failing steps / active
steps, active = the two chains already differ), the median and the p99 of propagation / L_k are averages of the two
levels' values. Step-wise shares come from <step-dir>/stepwise.json (scripts/e20_stepwise.py); a
missing file prints "--". Columns: share of steps where the paper's one-step bound holds, share of samples where its final bound holds,
propagation / L_k. Underlined (\\bad): the paper's claim fails (a holding share < 100%, a ratio > 1).
"""
import argparse
import json
from pathlib import Path

ROWS = [("FM + Euler", "checkerboard", "toy_checkerboard", "euler"),
        ("FM + Euler", "8 Gaussians", "toy_8gaussians_b16k", "euler"),
        ("FM + Euler", "U-maze planner", "maze2d_umaze/maze_unet_cond", "euler"),
        None,
        ("VP + DDIM", "checkerboard", "ddpm_checkerboard", "ddim"),
        ("VP + DDIM", "8 Gaussians", "ddpm_8gaussians", "ddim"),
        None,
        ("VP + DDPM", "checkerboard", "ddpm_checkerboard", "ddpm"),
        ("VP + DDPM", "8 Gaussians", "ddpm_8gaussians", "ddpm"),
        ("VP + DDPM", "U-maze planner", "maze2d_umaze/maze_unet_vp", "ddpm")]


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def pct(x, bad):
    if x is None:
        return "--"
    s = "100\\%" if x >= 0.99995 else (f"{100 * x:.2f}\\%" if x >= 0.995 else f"{100 * x:.0f}\\%")
    return f"\\bad{{{s}}}" if bad else s


def num(x):
    s = f"{x:.2f}" if x < 1 else (f"{x:.1f}" if x < 10 else f"{x:.0f}")
    return f"\\bad{{{s}}}" if x > 1 else s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--forbid-dir", default="e20_forbid10")
    p.add_argument("--step-dir", default="e20_forbid10")
    a = p.parse_args()
    for row in ROWS:
        if row is None:
            print("\\midrule"); continue
        fam, data, run, sampler = row
        f = Path("runs") / run / a.forbid_dir / "results.json"
        if not f.exists():
            print(f"{fam} & {data} & -- & -- & -- & --\\\\  % missing {f}"); continue
        R = [r for r in json.load(open(f))["rows"] if r["sampler"] == sampler]
        hold = mean([r["oracle"]["holds_paper"]["frac"] for r in R])
        med = mean([r["oracle"]["propagation_over_paper"]["median"] for r in R])
        p99 = mean([r["oracle"]["propagation_over_paper"]["p99"] for r in R])
        sf = Path("runs") / run / a.step_dir / "stepwise.json"
        step = mean([r["local"]["share_of_active_steps"] for r in json.load(open(sf))["rows"]
                     if r["sampler"] == sampler]) if sf.exists() else None
        step = None if step is None else 1 - step          # share of active steps where the bound HOLDS
        print(f"{fam} & {data} & {pct(step, step is not None and step < 0.99995)} & {pct(hold, hold < 0.99995)} & "
              f"{num(med)} & {num(p99)}\\\\")


if __name__ == "__main__":
    main()
