"""E22: full Table 2 of poster_theo.tex (LaTeX rows) from the unified U-maze runs, 3 seeds.

    PYTHONPATH=scripts python scripts/e22_latex.py

Mean certified NFE over seeds, "--" if a seed certifies nothing; best certified method per family in bold (Muninn
under its own certificate excluded: different guarantee). Own certificate (budget = eta, d to Euler-100 for FM, to
DDPM-100 for VP): mean NFE, worst test violation over seeds in parentheses, underlined if > alpha = 0.05.
"""
from e22_table import FM, VP, load, cell

FM_M = ["euler", "muninn", "ab2", "free_plain", "free", "probe_score"]
VP_M = ["static", "muninn", "plain", "gaware", "gaware_probe"]


def num(x):
    return "--" if x is None else (f"{x:.0f}" if x >= 99.95 else f"{x:.1f}")


def family(agg, n, eta, methods):
    vals = [cell(agg[(eta, m)], n) for m in methods]
    best = min((v[0] for v in vals if v), default=None)
    if all(v and abs(v[0] - best) < 0.05 for v in vals):          # all tied: no winner
        best = None
    return [("\\textbf{%s}" % num(v[0]) if v and best is not None and abs(v[0] - best) < 0.05 else num(v and v[0])) for v in vals]


def own(rows, key):
    c = sum(r["cost"] for r in rows) / len(rows)
    pv = max(r[key] for r in rows)
    s = f"{100 * pv:.1f}\\%"
    if pv > 0.05:
        s = r"\underline{" + s + "}"
    return f"{num(c)} ({s})"


def main():
    fm, n_fm = load(FM)
    own_fm, n_own = load(FM, "muninn_own.json")
    vp, n_vp = load(VP)
    etas = sorted({e for e, _ in fm})
    for eta in etas:
        cols = family(fm, n_fm, eta, FM_M) + [own(own_fm[(eta, "muninn_own")], "p_viol_full")]
        cols += family(vp, n_vp, eta, VP_M) + [own(vp[(eta, "muninn_own")], "p_viol")]
        print(f"{eta:g} & " + " & ".join(cols) + r"\\")


if __name__ == "__main__":
    main()
