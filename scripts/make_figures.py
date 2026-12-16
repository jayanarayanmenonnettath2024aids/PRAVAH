"""README figures, read straight from existing outputs (no model runs, no new numbers)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#c9c5bb", "axes.labelcolor": "#465063",
                     "xtick.color": "#465063", "ytick.color": "#465063", "text.color": "#1c2230",
                     "axes.grid": True, "grid.color": "#ece9e2", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
INK, MUTED, ACCENT = "#1c2230", "#cbd5e1", "#c2410c"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def find(obj, key):
    """First value for key anywhere in nested JSON."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find(v, key)
            if r is not None:
                return r
    return None


# 1. Rail CPC by method (REAL, held-out cells) -------------------------------------------
res = load("rail_recovery.json")["results"]
labels = [k for k in res if "CPC" in res[k]]   # skips the noise-robustness row (CPC_mean)
vals = [res[k]["CPC"] for k in labels]
fig, ax = plt.subplots(figsize=(8, 0.5 * len(vals) + 1.2))
best = max(vals)
ax.barh(labels[::-1], vals[::-1], color=[ACCENT if x == best else MUTED for x in vals[::-1]])
for i, x in enumerate(vals[::-1]):
    ax.text(x + 0.005, i, f"{x:.4f}", va="center", color=INK, fontsize=9)
ax.grid(axis="y", visible=False); ax.set_xlim(0, 1); ax.set_xlabel("Common Part of Commuters (higher is better)")
fig.suptitle("Rail state x state x commodity recovery, 2024-25  [REAL]", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "rail_cpc_by_method.png", dpi=160); plt.close(fig)

NICE = {"N1_last_month": "Last month (naive)", "SN_same_month_last_year": "Same month last year (naive)",
        "SNg_seasonal_x_recent_growth": "PRAVAH: seasonal x recent growth", "pooled_25": "PRAVAH: pooled"}

# 2. Monthly roll-forward WAPE by method (REAL, h=1) ---------------------------------------
summ = [r for r in load("monthly_rollforward.json")["summary"] if r["h"] == 1]
flows = list(dict.fromkeys(r["series"] for r in summ))
methods = list(dict.fromkeys(r["method"] for r in summ))
val = {(r["series"], r["method"]): r["wape"] for r in summ}
fig, ax = plt.subplots(figsize=(8, 3.8))
w = 0.8 / len(methods)
for j, m in enumerate(methods):
    xs = [i + j * w for i in range(len(flows))]
    ys = [val.get((f, m), float("nan")) for f in flows]
    ax.bar(xs, ys, w, label=NICE.get(m, m), color=["#cbd5e1", "#94a3b8", ACCENT, "#7c2d12"][j % 4])
ax.set_xticks([i + 0.4 - w / 2 for i in range(len(flows))], flows)
ax.set_ylabel("WAPE, 1 month ahead (lower is better)")
ax.set_title("Monthly e-way bill value roll-forward, 1 month ahead  [REAL]", loc="left")
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
ax.grid(axis="x", visible=False)
ax.set_ylim(0, max(val.values()) * 1.35)
fig.tight_layout(); fig.savefig(FIG / "monthly_wape_by_method.png", dpi=160); plt.close(fig)

# 3. Western DFC scenario P5-P50-P95 (SCENARIO) --------------------------------------------
sc = load("scenario_wdfc.json")
series = [("Freight diverted to rail (Mt/yr)", "diverted_Mt_per_yr"),
          ("Truck trips avoided (lakh/yr)", "truck_trips_avoided_lakh_per_yr"),
          ("Corridor CO2 change (%)", "corridor_co2_change_pct")]
series = [(t, k) for t, k in series if k and find(sc, k) is not None]
fig, axes = plt.subplots(1, len(series), figsize=(3.0 * len(series), 2.8))
for ax, (title, key) in zip(axes if len(series) > 1 else [axes], series):
    lo, mid, hi = find(sc, key)
    ax.errorbar([0], [mid], yerr=[[mid - lo], [hi - mid]], fmt="o", color=ACCENT, capsize=10, lw=2.5, ms=9)
    ax.grid(axis="x", visible=False)
    for y, s in ((lo, "P5"), (mid, "P50"), (hi, "P95")):
        ax.text(0.08, y, f"{s} {y:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xticks([]); ax.set_xlim(-0.3, 0.6); ax.set_title(title, fontsize=9, loc="left")
fig.suptitle("Western DFC scenario vs reference, 4000 draws  [SCENARIO: 100% eligibility, no capacity limit]",
             fontsize=9, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(FIG / "wdfc_scenario_range.png", dpi=160); plt.close(fig)
print("figures written to", FIG)
