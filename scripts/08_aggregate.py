"""
Script 08 — Aggregate other-agent results (scripts 03, 04, 05) into 5-seed tables.

Prints mean ± sd over seeds for:
  * map readout and responsive sets (main and linear-head ablation)
  * goal-location error / entropy per condition and m (N = 20k)
  * controls 3a (no goal) and 3b (non-agent field)
  * the N sweep (observer's own experience) under condition A
  * the amortised baseline and L*, the number of labelled episodes at which it
    matches A's error (log-linear interpolation in L), at m = 8 and m = 32

Writes outputs/results/other_agent_summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rofm.results import LABEL_COUNTS, PAPER_SEEDS, crossing, records

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "results"
MS = ["1", "2", "4", "8", "16", "32", "64", "128"]
CONDS = ["A", "A_prime", "C", "B", "D", "D_prime"]
NS = [0, 250, 1000, 5000, 20000]


def ms(v) -> str:
    v = np.asarray(v, float)
    return f"{v.mean():.2f}±{v.std(ddof=1) if len(v) > 1 else 0:.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=PAPER_SEEDS)
    seeds = parser.parse_args().seeds
    summary = {"seeds": list(seeds)}

    def load(pattern, *, optional=False):
        return records(RES, pattern, seeds, optional=optional)

    print("== Map readout (triangulated) ==")
    for tag, label in [("", "main (MLP head)"), ("_abl_linear", "ablation (linear head)")]:
        r = load(f"map_readout{tag}_seed{{s}}.json", optional=bool(tag))
        if not r:
            continue
        corr = [np.mean(x["corr_per_entity"]) for x in r]
        print(
            f"  {label:24s} n={len(r)}  mean corr {ms(corr)}  map err {ms([x['map_err'] for x in r])}"
            f"  (oracle {r[0]['map_err_oracle']:.2f}, chance {r[0]['map_err_chance']:.2f})"
            f"  responsive sets {[x.get('responsive_set') for x in r]}"
        )
        summary[f"readout{tag}"] = {"corr": corr, "map_err": [x["map_err"] for x in r]}

    oa = load("other_agent/other_agent_N20000_seed{s}.json")
    if oa:
        print(f"\n== Goal-location error, N=20k, {len(oa)} seeds (chance {oa[0]['chance_err']:.2f}) ==")
        print("  m    " + "".join(f"{c:>12s}" for c in CONDS))
        tab = {}
        for m in MS:
            row = {c: [x["clone"][c][m]["err"] for x in oa] for c in CONDS}
            tab[m] = {c: float(np.mean(v)) for c, v in row.items()}
            print(f"  {m:>3s}  " + "".join(f"{ms(row[c]):>12s}" for c in CONDS))
        print(f"\n  Posterior entropy (nats; uniform = {np.log(64):.2f})")
        for m in MS:
            print(f"  {m:>3s}  " + "".join(f"{ms([x['clone'][c][m]['entropy'] for x in oa]):>12s}" for c in CONDS))
        summary["clone_err"] = tab

        print("\n== 3a no-goal wind: entropy differences, same episodes (negative = first more confident) ==")
        for m in MS:
            w = [x["wind_nogoal_paired"][m] for x in oa]
            c = [x["clone_paired"][m] for x in oa]
            print(
                f"  m={m:>3s}  wind: A-D' {ms([q['A_minus_Dprime']['entropy'] for q in w])}  "
                f"D'-D {ms([q['Dprime_minus_D']['entropy'] for q in w])}   |  clone: A-D' "
                f"{ms([q['A_minus_Dprime']['entropy'] for q in c])}  "
                f"D'-D {ms([q['Dprime_minus_D']['entropy'] for q in c])}"
            )
        for wind, label in [("wind_field", "3b non-agent field"), ("wind_matched", "3c matched marginals")]:
            print(f"\n== {label}: AUC clone vs wind (score = loglik - generic on same entities) ==")
            conds = list(oa[0][wind].keys())
            print("  m     " + "".join(f"{c:>12s}" for c in conds))
            for m in MS:
                print(f"  {m:>3s}   " + "".join(f"{ms([x[wind][c][m]['auc'] for x in oa]):>12s}" for c in conds))
            summary[f"{wind}_auc"] = {c: {m: [x[wind][c][m]["auc"] for x in oa] for m in MS} for c in conds}

    print("\n== N sweep (condition A) ==")
    nsw = {}
    for N in NS:
        r = load(f"other_agent/other_agent_nsweep_N{N}_seed{{s}}.json", optional=True)
        if not r:
            continue
        rd = load(f"map_readout_N{N}_seed{{s}}.json", optional=True)
        nsw[N] = {m: [x["clone"]["A"][m]["err"] for x in r] for m in MS}
        print(
            f"  N={N:>6}  map err {ms([x['map_err'] for x in rd]) if rd else '-':>10s}  "
            f"R={[x['responsive_set'] for x in r]}  "
            + "  ".join(f"m={m}:{ms(nsw[N][m])}" for m in ("1", "8", "32", "128"))
        )
    summary["nsweep_err_A"] = {str(k): v for k, v in nsw.items()}

    print("\n== Amortised baseline ==")
    am = {}
    for L in LABEL_COUNTS:
        r = load(f"amortised/amortised_L{L}_seed{{s}}.json")
        am[L] = {m: float(np.mean([x["err"][m] for x in r])) for m in MS}
        print(f"  L={L:>6}  n={len(r)}  " + "  ".join(f"m={m}:{ms([x['err'][m] for x in r])}" for m in MS))
    summary["amortised_err"] = {str(k): v for k, v in am.items()}

    if oa and len(am) >= 2:
        print("\n== L*: labelled episodes for the amortised baseline to match A ==")
        Ls = sorted(am)
        for m in ("8", "32"):
            a = float(np.mean([x["clone"]["A"][m]["err"] for x in oa]))
            Lstar = crossing({L: am[L][m] for L in Ls}, a)
            if Lstar is None:
                verdict = f"> {Ls[-1]} (not reached)"
            elif Lstar == Ls[0]:
                verdict = f"<= {Ls[0]}"
            else:
                verdict = f"~{Lstar:,.0f}"
            print(f"  m={m}: A err {a:.2f}; L* {verdict}")
            summary[f"Lstar_m{m}"] = verdict

    (RES / "other_agent_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
