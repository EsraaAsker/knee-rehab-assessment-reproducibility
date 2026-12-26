# WHAT IT DOES: Draft figures for the knee rehab journal paper. Every value plotted here is copied from the tables of KneePaper v44 (Table 4, Table 5, Table 6, Table 7 of v66). Nothing is estimated or invented. These are drafts for revi
# FILE: figures/make_figures.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Draft figures for the knee rehab journal paper.

Every value plotted here is copied from the tables of KneePaper v44
(Table 4, Table 5, Table 6, Table 7 of v66). Nothing is estimated or invented.
These are drafts for review, not final artwork.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})

FOOT = "Draft from KneePaper v66 table values. Not final artwork."

# ---------- Figure A: normalisation effect by cohort (Table 4) ----------
arms = [
    ("KneE-PAD\n5 folds", 71.95, 1.11, 74.98, 2.19),
    ("PHYTMO squat\n26 folds", 73.30, 13.0, 72.40, 14.6),
    ("PHYTMO knee\nflex. 30 folds", 85.60, 10.6, 86.40, 8.3),
    ("GAITEX dorso-\nflex. 19 folds", 91.45, 12.4, 96.78, 4.7),
    ("GAITEX gait\nsim. 18 folds", 90.79, 13.19, 93.51, 12.94),
]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
x = np.arange(len(arms))
w = 0.36
default = [a[1] for a in arms]; default_sd = [a[2] for a in arms]
std = [a[3] for a in arms];     std_sd = [a[4] for a in arms]
ax.bar(x - w/2, default, w, yerr=default_sd, capsize=3,
       label="default (base counterpart)", color="#9fb6cd", edgecolor="#33475b", linewidth=0.6)
ax.bar(x + w/2, std, w, yerr=std_sd, capsize=3,
       label="per-participant standardised (loo counterpart)", color="#c0504d", edgecolor="#5a2422", linewidth=0.6)
for i, a in enumerate(arms):
    gain = a[3] - a[1]
    top = max(a[1] + a[2], a[3] + a[4])
    ax.annotate(f"{gain:+.2f}", (x[i], top + 2.0), ha="center", fontsize=9,
                color="#5a2422" if gain > 0 else "#333333", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([a[0] for a in arms], fontsize=8.5)
ax.set_ylabel("L2 balanced accuracy, correct vs wrong (%)")
ax.set_ylim(0, 120)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_title("Per-participant standardisation: the same arm on three cohorts (IMU-only descriptors)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5)
ax.text(0.99, -0.28, FOOT, transform=ax.transAxes, ha="right", fontsize=7, color="#666666")
fig.savefig("/tmp/pkg/DRAFT_FigA_normalisation_by_cohort.png")
plt.close(fig)

# ---------- Figure B: gain by base-accuracy tercile (Tables 5 and 6) ----------
fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.1), sharey=True)
groups = ["weakest\nthird", "middle\nthird", "strongest\nthird"]

def panel(ax, bases, gains, err, title, note):
    pos = [i for i in range(3)]
    colors = ["#c0504d", "#9fb6cd", "#9fb6cd"]
    ax.bar(pos, gains, 0.55, yerr=err, capsize=3, color=colors,
           edgecolor="#33475b", linewidth=0.6)
    ax.axhline(0, color="#333333", linewidth=0.8)
    for i, g in enumerate(gains):
        hi = g + (err[1][i] if err is not None else 0)
        lo = g - (err[0][i] if err is not None else 0)
        if g >= 0:
            ax.annotate(f"{g:+.2f}", (i, hi + 0.7), ha="center", va="bottom", fontsize=9, fontweight="bold")
        else:
            ax.annotate(f"{g:+.2f}", (i, lo - 0.7), ha="center", va="top", fontsize=9, fontweight="bold")
        ax.annotate(f"base {bases[i]:.3f}", (i, -11.0), ha="center", fontsize=7.5, color="#555555")
    ax.set_xticks(pos); ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel(note, fontsize=7.5, color="#666666", labelpad=6)

panel(axes[0], [0.669, 0.861, 0.982], [8.44, -1.41, -2.06], None, "98 folds, three cohorts (Table 5)", "no interval reported for these terciles")
err = np.array([[12.00-4.48, 1.24-(-0.60), -1.43-(-3.93)],
                [19.90-12.00, 2.72-1.24, 0.00-(-1.43)]])
panel(axes[1], [0.706, 0.960, 1.000], [12.00, 1.24, -1.43], err, "42 folds with a second seed (Table 6)", "bars carry bootstrap 95% intervals, 2,000 draws over folds")
axes[0].set_ylabel("gain from per-participant standardisation (points)")
axes[0].set_ylim(-12, 23)
axes[0].set_yticks([-10, -5, 0, 5, 10, 15, 20])
fig.suptitle("Where per-participant standardisation pays: folds grouped by base accuracy", fontsize=10)
fig.text(0.99, 0.005, FOOT, ha="right", fontsize=7, color="#666666")
fig.tight_layout(rect=[0, 0.03, 1, 0.94])
fig.savefig("/tmp/pkg/DRAFT_FigB_gain_by_base_tercile.png")
plt.close(fig)

# ---------- Figure C: ported network vs descriptor arm on PHYTMO (Tables 4 and 7) ----------
fig, ax = plt.subplots(figsize=(5.6, 4.6))
labels = ["squat-to-chair", "knee flexion-extension"]
desc = [73.30, 85.60]; desc_sd = [13.0, 10.6]
port = [64.10, 76.30]; port_sd = [2.00, 4.60]
x = np.arange(2); w = 0.34
ax.bar(x - w/2, desc, w, yerr=desc_sd, capsize=3, label="ExtraTrees on descriptors",
       color="#9fb6cd", edgecolor="#33475b", linewidth=0.6)
ax.bar(x + w/2, port, w, yerr=port_sd, capsize=3, label="ported neural model (IMU-only)",
       color="#c0504d", edgecolor="#5a2422", linewidth=0.6)
for i in range(2):
    ax.annotate(f"{(port[i]-desc[i]):+.1f}", (x[i], max(desc[i]+desc_sd[i], port[i]+port_sd[i]) + 1.5),
                ha="center", fontsize=9, color="#5a2422")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("L2 balanced accuracy, correct vs wrong (%)")
ax.set_ylim(0, 105)
ax.set_title("PHYTMO: the descriptor arm and the ported network, per exercise")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, fontsize=8.5)
ax.text(0.99, -0.30, "Descriptor arm scores one repetition; the network scores four overlapping sub-windows of it.", transform=ax.transAxes, ha="right", fontsize=7, color="#666666")
ax.text(0.99, -0.40, FOOT, transform=ax.transAxes, ha="right", fontsize=7, color="#666666")
fig.savefig("/tmp/pkg/DRAFT_FigC_phytmo_ported_vs_descriptor.png")
plt.close(fig)
print("figures written")
