"""Figure + table: catch rate vs controller weight (stage 3, 1000 episodes each).

Usage (from the repository root):
    python scripts/plot_controller_fade.py results/evals docs/figures
"""
import json, math, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/evals")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/figures")

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

ws = [1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
best = json.loads((R / "stage3_best_share.json").read_text())
rows = [dict(w=1.0, ppo=best["success_rate"], ppo_lo=best["ci_low"], ppo_hi=best["ci_high"],
             share=best["control_share"]["policy_share"], ctrl=0.579, ctrl_lo=wilson(579, 1000)[0],
             ctrl_hi=wilson(579, 1000)[1])]
for w in ws[1:]:
    f = json.loads((R / f"fade_w{int(round(w*100)):03d}.json").read_text())
    c = json.loads((R / f"ctrl_only_w{w:.2f}.json").read_text())
    rows.append(dict(w=w, ppo=f["success_rate"], ppo_lo=f["ci_low"], ppo_hi=f["ci_high"],
                     share=f["control_share"]["policy_share"], ctrl=c["success_rate"],
                     ctrl_lo=c["ci_low"], ctrl_hi=c["ci_high"]))

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
x = [r["w"] for r in rows]
for key, col, mk, name in (("ppo", BLUE, "o", "Residual PPO (controller faded to w)"),
                           ("ctrl", ORANGE, "s", "Controller alone at weight w")):
    y = [100*r[key] for r in rows]
    a.fill_between(x, [100*r[key+"_lo"] for r in rows], [100*r[key+"_hi"] for r in rows],
                   color=col, alpha=0.15, linewidth=0)
    a.plot(x, y, color=col, linewidth=2, marker=mk, markersize=7, label=name,
           markeredgecolor="white", markeredgewidth=1.5)
a.annotate(f"{100*rows[0]['ppo']:.1f}%", (1.0, 100*rows[0]["ppo"]), xytext=(8, 6),
           textcoords="offset points", ha="left", color=INK)
a.annotate(f"{100*rows[0]['ctrl']:.1f}%", (1.0, 100*rows[0]["ctrl"]), xytext=(8, -14),
           textcoords="offset points", ha="left", color=INK)
a.set_xlim(1.02, 0.68); a.set_ylim(0, 80)
a.set_xlabel("Controller weight w  (action = w·controller + s(w)·policy)")
a.set_ylabel("Stage 3 catch rate (%)")
a.set_title("Catch rate as the controller is faded out", loc="left", color=INK)
a.grid(axis="y", color=GRID); a.set_axisbelow(True)
for s in ("top", "right"): a.spines[s].set_visible(False)
a.legend(frameon=False, loc="lower left")

b.bar([f"{r['w']:.2f}" for r in rows], [100*r["share"] for r in rows], color=BLUE, width=0.6)
for i, r in enumerate(rows):
    b.text(i, 100*r["share"] + 1.5, f"{100*r['share']:.0f}", ha="center", color=INK, fontsize=9)
b.set_ylim(0, 65); b.set_xlabel("Controller weight w"); b.set_ylabel("PPO share of control effort (%)")
b.set_title("How much of the control PPO provides", loc="left", color=INK)
b.grid(axis="y", color=GRID); b.set_axisbelow(True)
for s in ("top", "right"): b.spines[s].set_visible(False)
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "controller_fade.png", dpi=200)
fig.savefig(OUT / "controller_fade.pdf")

lines = ["| Controller weight w | Residual PPO (95% CI) | Controller alone (95% CI) | PPO gain | PPO share of control |",
         "|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['w']:.2f} | {100*r['ppo']:.1f}% ({100*r['ppo_lo']:.1f}-{100*r['ppo_hi']:.1f}) | "
                 f"{100*r['ctrl']:.1f}% ({100*r['ctrl_lo']:.1f}-{100*r['ctrl_hi']:.1f}) | "
                 f"+{100*(r['ppo']-r['ctrl']):.1f} | {100*r['share']:.0f}% |")
(OUT / "controller_fade_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
