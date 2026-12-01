"""Table 2 of poster_theo.tex (LaTeX rows): the unified U-maze runs (E22, 3 seeds), with Muninn's OFFICIAL code (E23)
as the Muninn column.

    PYTHONPATH=scripts python scripts/e22_latex.py                # FM half: Euler | Muninn | AB2 | w/o G | ours | +probe
    PYTHONPATH=scripts python scripts/e22_latex.py --euler-base   # FM half: Euler | Muninn | w/o G | ours (E24, Euler grid)

Columns. FM: Euler | Muninn | AB2 | w/o G | ours | +probe.   VP: static | Muninn | w/o G | ours | +probe.
Certified methods (E22): mean certified NFE over seeds, "--" if a seed certifies nothing, the fewest per family in
bold. Muninn [1] (E23: official code, budget = eta, i.e. its own certificate, not certified by us, hence never bold):
mean cost over seeds, then the worst test violation rate over seeds in percent, underlined if > alpha = 5%; FM:
"vs its own full chain (Euler-100) / vs the exact ODE (RK4-400)", VP: vs the full DDPM-100 chain (same noise).
"""
import argparse
from pathlib import Path

from e22_table import FM, FM23, VP, VP23, cell, load, load_official, official_cell

FM24 = Path("runs/maze2d_umaze/maze_unet_cond/e24_euler")   # ours on an Euler-100 grid (e19_policy_maze.py --base euler)

FM_M = ["euler", "ab2", "free_plain", "free", "probe_score"]   # Muninn is inserted after the first column
VP_M = ["static", "plain", "gaware", "gaware_probe"]


def num(x):
    return "--" if x is None else (f"{x:.0f}" if x >= 99.95 else f"{x:.1f}")


def family(agg, n, eta, methods):
    vals = [cell(agg[(eta, m)], n) for m in methods]
    best = min((v[0] for v in vals if v), default=None)
    if all(v and abs(v[0] - best) < 0.05 for v in vals):          # all tied: no winner
        best = None
    return [("\\textbf{%s}" % num(v[0]) if v and best is not None and abs(v[0] - best) < 0.05 else num(v and v[0]))
            for v in vals]


def pct(p):
    s = f"{100 * p:.0f}" if p >= 0.9995 else f"{100 * p:.1f}"
    return r"\underline{" + s + "}" if p > 0.05 else s


def muninn(rows, n):
    o = official_cell(rows, n)
    if o is None:
        return "--"
    viol = [pct(o[3])] + ([pct(o[4])] if o[4] is not None else [])
    return f"{num(o[0])} ({' / '.join(viol)})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--euler-base", action="store_true", help="FM half without AB2: ours from E24 (Euler grid)")
    euler = p.parse_args().euler_base
    fm, n_fm = load(FM)
    if euler:                                         # E24 rows: free_plain / free on the Euler grid
        fm24, n24 = load(FM24)
        assert n24 == n_fm
        fm = {**{k: v for k, v in fm.items() if k[1] == "euler"}, **fm24}
    vp, n_vp = load(VP)
    off_fm, n_ofm = load_official(FM23)
    off_vp, n_ovp = load_official(VP23)
    print(f"% seeds: FM {n_fm} (official Muninn {n_ofm}), VP {n_vp} (official Muninn {n_ovp})")
    for eta in sorted({e for e, _ in fm}):
        f, v = family(fm, n_fm, eta, ["euler", "free_plain", "free"] if euler else FM_M), family(vp, n_vp, eta, VP_M)
        cols = f[:1] + [muninn(off_fm[eta], n_ofm)] + f[1:] + v[:1] + [muninn(off_vp[eta], n_ovp)] + v[1:]
        print(f"{eta:g} & " + " & ".join(cols) + r"\\")


if __name__ == "__main__":
    main()
