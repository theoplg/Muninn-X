"""E22: Table 2 of the poster from the unified U-maze runs (3 seeds per family).

    python scripts/e22_table.py

Reads runs/maze2d_umaze/maze_unet_cond/e22/seed*/results.json (FM: e19_policy_maze.py --baselines),
         runs/maze2d_umaze/maze_unet_cond/e22/seed*/muninn_own.json (FM: Muninn under its own certificate),
         runs/maze2d_umaze/maze_unet_vp/e22/seed*/results.json (VP: e21_vp_policy.py).
Prints, per eta and method, the certified cost: mean over seeds (min-max), "--" if some seed certifies nothing,
the largest test violation rate over seeds, and the gains used in the poster.
"""
import json
from collections import defaultdict
from pathlib import Path

FM = Path("runs/maze2d_umaze/maze_unet_cond/e22")
VP = Path("runs/maze2d_umaze/maze_unet_vp/e22")


def load(root, name="results.json", key="results"):
    agg = defaultdict(list)
    files = sorted(root.glob(f"seed*/{name}"))
    for f in files:
        for r in json.load(open(f))[key]:
            agg[(r["eta"], r.get("method", "muninn_own"))].append(r)
    return agg, len(files)


def cell(rows, n):
    c = [r["cost"] for r in rows if r.get("cost") is not None]
    if len(c) < n:
        return None
    return sum(c) / len(c), min(c), max(c), max(r.get("p_viol", r.get("p_viol_full", 0.0)) for r in rows)


def fmt(x):
    return "--" if x is None else f"{x[0]:.1f} ({x[1]:.0f}-{x[2]:.0f})"


def main():
    fm, n_fm = load(FM)
    own, n_own = load(FM, "muninn_own.json")
    vp, n_vp = load(VP)
    print(f"seeds: FM {n_fm}, FM own-cert {n_own}, VP {n_vp}")
    etas = sorted({e for e, _ in fm} | {e for e, _ in vp})
    fm_m = ["euler", "muninn", "ab2", "free_plain", "free", "probe_score", "probe_feat"]
    vp_m = ["static", "muninn", "muninn_own", "plain", "gaware", "gaware_probe"]
    print("\nFM (d to the exact ODE)")
    for eta in etas:
        cells = {m: cell(fm[(eta, m)], n_fm) for m in fm_m}
        ab2, ours = cells["ab2"], cells["free"]
        gain = f"{ab2[0] / ours[0]:.2f}x" if ab2 and ours else "--"
        print(f" eta={eta:<6}" + "".join(f" | {m}: {fmt(cells[m])}" for m in fm_m) + f" | gain ours/AB2 {gain}"
              + f" | max pv {max((c[3] for c in cells.values() if c), default=0):.3f}")
    if n_own:
        print("\nFM, Muninn under its own certificate (budget = eta)")
        for eta in etas:
            rows = own[(eta, "muninn_own")]
            if rows:
                print(f" eta={eta:<6} cost {fmt(cell(rows, n_own))} | P(d to Euler-100 > eta) max "
                      f"{max(r['p_viol_full'] for r in rows):.4f} | P(d to exact > eta) max "
                      f"{max(r['p_viol_exact'] for r in rows):.4f}")
    print("\nVP (d to the full DDPM-100 chain, same noise)")
    for eta in etas:
        cells = {m: cell(vp[(eta, m)], n_vp) for m in vp_m}
        mun, ours = cells["muninn"], cells["gaware"]
        gain = f"{mun[0] / ours[0]:.2f}x" if mun and ours else "--"
        print(f" eta={eta:<6}" + "".join(f" | {m}: {fmt(cells[m])}" for m in vp_m) + f" | gain ours/Muninn {gain}"
              + f" | max pv {max((c[3] for m, c in cells.items() if c and m != 'muninn_own'), default=0):.3f}")


if __name__ == "__main__":
    main()
