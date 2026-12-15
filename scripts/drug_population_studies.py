"""Drug comparison on the 01-08 population: baseline vs enalapril vs nifedipine.
Uses every sample that has finished ejection (LV phase reached isovolumic relaxation) in all three arms.
usage: python scripts/drug_population_figures.py [root]   (default root: ~/sharedscratch/physcardems_runs)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KPA_TO_MMHG = 7.50062
root = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "sharedscratch" / "physcardems_runs")
ARMS = {"baseline": "#6B7686", "enalapril": "#2F6DB5", "nifedipine": "#B4472B"}


def load(arm):
    out = {}
    for f in sorted((root / f"popht_01-08_population_{arm}").glob("s*/log.csv")):
        d = pd.read_csv(f)
        if (d.phase_lv >= 3).any():                      # past ejection: EDV, ESV, peak pressure are final
            out[f.parent.name] = d
    return out


runs = {arm: load(arm) for arm in ARMS}
common = sorted(set.intersection(*(set(r) for r in runs.values())))
print(f"samples past ejection in all three arms: {len(common)} " + str({a: len(r) for a, r in runs.items()}))
if not common:
    sys.exit("nothing to plot yet")

rows = []
for s in common:
    for arm in ARMS:
        d = runs[arm][s]
        ej = d[d.phase_lv <= 2]                            # up to the end of ejection
        edv, esv = ej.V_lv_mL.max(), ej.V_lv_mL.min()
        rows.append(dict(sample=s, arm=arm, EDV=edv, ESV=esv, SV=edv - esv, EF=100 * (edv - esv) / edv,
                         Pmax=d.P_lv_kPa.max() * KPA_TO_MMHG))
tab = pd.DataFrame(rows)
tab.to_csv("drug_population_summary.csv", index=False)
print(tab.groupby("arm")[["EDV", "ESV", "SV", "EF", "Pmax"]].agg(["mean", "std"]).round(1))

# figure 1: LV PV loops, one faint line per heart, the s000 heart bold
fig, ax = plt.subplots(figsize=(6.5, 5))
for arm, col in ARMS.items():
    for s in common:
        d = runs[arm][s]
        ax.plot(d.V_lv_mL, d.P_lv_kPa * KPA_TO_MMHG, color=col, lw=2.5 if s == "s000" else 0.6,
                alpha=1.0 if s == "s000" else 0.35, label=arm if s == "s000" or (s == common[0] and "s000" not in common) else None)
ax.set_xlabel("LV volume (mL)", fontsize=14); ax.set_ylabel("LV pressure (mmHg)", fontsize=14)
ax.tick_params(labelsize=12); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=12); ax.set_title(f"LV pressure-volume loops, {len(common)} hearts", fontsize=15)
fig.tight_layout(); fig.savefig("drug_population_pv_loops.png", dpi=200); plt.close(fig)

# figure 2: paired change from baseline, per heart, for stroke volume and peak pressure
fig, axs = plt.subplots(1, 2, figsize=(9, 4.5))
for ax, (q, unit) in zip(axs, (("SV", "mL"), ("Pmax", "mmHg"))):
    base = tab[tab.arm == "baseline"].set_index("sample")[q]
    for i, arm in enumerate(("enalapril", "nifedipine")):
        delta = tab[tab.arm == arm].set_index("sample")[q] - base
        x = i + np.random.default_rng(0).uniform(-0.12, 0.12, len(delta))
        ax.scatter(x, delta, color=ARMS[arm], s=28, alpha=0.8)
        ax.plot([i - 0.25, i + 0.25], [delta.median()] * 2, color="#14213D", lw=2.5)
        ax.text(i, ax.get_ylim()[1] if False else delta.max(), f"median {delta.median():+.1f}", ha="center",
                va="bottom", fontsize=11)
    ax.axhline(0, color="#9AA5B4", lw=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["enalapril", "nifedipine"], fontsize=12)
    ax.set_ylabel(f"change from baseline ({unit})", fontsize=13)
    ax.set_title({"SV": "Stroke volume", "Pmax": "Peak LV pressure"}[q], fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("drug_population_paired_change.png", dpi=200); plt.close(fig)
print("wrote drug_population_pv_loops.png, drug_population_paired_change.png, drug_population_summary.csv")