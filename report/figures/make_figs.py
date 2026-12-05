"""Figures for the CAPE talk and report, from runs_tp2.csv (cluster/export_runs.py).
Writes slides/*.png (16:9-friendly, large type) and paper/*.pdf (ACM column width).
usage: python make_figs.py   (run from this folder)"""
import csv, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# paper: light, validated pair (dataviz reference palette, slots 2 and 1)
# slides: dark, the talk deck's palette (lime CAPE, slate LRU, from the proposal deck)
THEMES = {
    "paper": dict(LRU="#eb6834", CAPE="#2a78d6", INK="#0b0b0b", INK2="#52514e", GRID="#e4e3df", BG="white",
                  GREYS=("#52514e", "#9a9893", "#d3d1cb"), FONT="DejaVu Sans"),
    "slides": dict(LRU="#6E7F99", CAPE="#C8F03C", INK="#ECEDEA", INK2="#9AA0A8", GRID="#2E343D", BG="#0F1114",
                   GREYS=("#C9CCD1", "#7A818B", "#3A414C"), FONT="Arial"),
}   # GREYS = queue / prefill / other: neutral, so policy colors keep one meaning
NAME = {"lru": "LRU", "cape": "CAPE", "off": "No prefix cache", "gd": "Cost only", "freq": "Frequency only", "noleaf": "No leaf rule"}

runs = list(csv.DictReader(open("runs_tp2.csv")))
for r in runs:
    for k in ("ttft_avg_s", "ttft_p90_s", "queue_s", "prefill_s"): r[k] = float(r[k])
    r["slow"] = float(r["slow"]); r["work_saved"] = float(r["work_saved"]) if r["work_saved"] else None
def sel(trace, slow, mode): return [r for r in runs if r["trace"] == trace and r["slow"] == slow and r["mode"] == mode]
def mean(rs, k): return st.mean(r[k] for r in rs)

TARGETS = {"slides": dict(scale=1.0, ext="png", font=13), "paper": dict(scale=0.52, ext="pdf", font=8)}

def style(ax, ygrid=True):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, length=3, width=0.8)
    if ygrid: ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)

def save(fig, name, t):
    fig.savefig(f"{t}/{name}.{TARGETS[t]['ext']}", dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)

def fig_work_saved(t, sc):
    # mean work saved, LRU vs CAPE, at the loads used for the TTFT comparison
    groups = [("Chat (7.5×)", "conversation", 7.5), ("Agent (11×)", "toolagent", 11)]
    fig, ax = plt.subplots(figsize=(6.4 * sc, 3.6 * sc)); style(ax)
    w = 0.34
    for i, (label, tr, x) in enumerate(groups):
        for j, m in enumerate(("lru", "cape")):
            v = 100 * mean(sel(tr, x, m), "work_saved")
            ax.bar(i + (j - 0.5) * (w + 0.03), v, w, color=COLOR[m], label=NAME[m] if i == 0 else None)
            ax.text(i + (j - 0.5) * (w + 0.03), v + 0.6, f"{v:.1f}%", ha="center", va="bottom", color=INK)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("Prefill work saved (%)", color=INK2); ax.set_ylim(0, 30)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    save(fig, "work_saved", t)

def fig_ttft_runs(t, sc):
    # mean TTFT of every run, LRU vs CAPE, one panel per trace (each with its own y scale)
    panels = [("Chat, 7.5×", "conversation", 7.5), ("Agent, 11×", "toolagent", 11)]
    fig, axes = plt.subplots(1, 2, figsize=(6.4 * sc, 3.6 * sc))
    for ax, (title, tr, x) in zip(axes, panels):
        style(ax)
        for j, m in enumerate(("lru", "cape")):
            rs = sel(tr, x, m); ys = sorted(r["ttft_avg_s"] for r in rs)
            xs = [j + (k - (len(ys) - 1) / 2) * 0.07 for k in range(len(ys))]
            ax.scatter(xs, ys, s=46 * max(sc, 0.8) ** 2, color=COLOR[m], edgecolor=BG, linewidth=1.2, zorder=3)
            mu = st.mean(ys)
            ax.plot([j - 0.25, j + 0.25], [mu, mu], color=INK, linewidth=1.6, zorder=2)
            ax.text(j + 0.29, mu, f"{mu:.2f} s", va="center", ha="left", color=INK)
        ax.set_xticks([0, 1], [NAME["lru"], NAME["cape"]]); ax.set_xlim(-0.5, 1.75)
        lo = min(r["ttft_avg_s"] for r in sel(tr, x, "cape")); hi = max(r["ttft_avg_s"] for r in sel(tr, x, "lru"))
        pad = (hi - lo) * 0.35; ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(title, color=INK, loc="left", fontsize=TARGETS[t]["font"])
    axes[0].set_ylabel("Mean TTFT per run (s)", color=INK2)
    fig.tight_layout(w_pad=2)
    save(fig, "ttft_runs", t)

def fig_load_sweep(t, sc):
    # chat: mean TTFT of every run at three loads (log scale: at 7x some runs' queues run away)
    loads = [8, 7.5, 7]
    fig, ax = plt.subplots(figsize=(6.4 * sc, 3.6 * sc)); style(ax)
    ax.set_yscale("log")
    for i, x in enumerate(loads):
        for j, m in enumerate(("lru", "cape")):
            ys = sorted(r["ttft_avg_s"] for r in sel("conversation", x, m))
            ax.scatter([i + (j - 0.5) * 0.28] * len(ys), ys, s=46 * max(sc, 0.8) ** 2, color=COLOR[m], edgecolor=BG,
                       linewidth=1.2, zorder=3, alpha=0.9)
        off = sel("conversation", x, "off")
        if off: ax.scatter([i + 0.42], [off[0]["ttft_avg_s"]], s=46 * max(sc, 0.8) ** 2, marker="o", facecolor=BG,
                           edgecolor=INK2, linewidth=1.4, zorder=3)
    ax.set_xticks(range(len(loads)), ["8× (lighter)", "7.5×", "7× (heavier)"])
    ax.set_xlabel("Trace replay slowed by", color=INK2)
    ax.set_ylabel("Mean TTFT per run (s, log)", color=INK2)
    ax.set_yticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"]); ax.minorticks_off()
    ax.set_xlim(-0.6, len(loads) - 0.4)
    h = [Line2D([], [], marker="o", linestyle="", color=COLOR[m], markersize=7 * sc, label=NAME[m]) for m in ("lru", "cape")]
    h.append(Line2D([], [], marker="o", linestyle="", markerfacecolor=BG, markeredgecolor=INK2, markersize=7 * sc, label=NAME["off"]))
    ax.legend(handles=h, frameon=False, loc="upper left")
    save(fig, "load_sweep", t)

def fig_ablation(t, sc):
    # chat 8x: work saved on the GPU (filled) vs the offline block-pool harness prediction (ring)
    harness = {"lru": 3.40, "gd": 3.59, "noleaf": 4.08, "freq": 5.50, "cape": 6.79}   # test_cape_pool.py, chat N=2000, 2048 blocks
    order = ["lru", "gd", "noleaf", "freq", "cape"]
    fig, ax = plt.subplots(figsize=(6.4 * sc, 3.2 * sc)); style(ax, ygrid=False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for i, m in enumerate(order):
        gpu = 100 * mean(sel("conversation", 8, m), "work_saved"); c = COLOR.get(m, INK2)
        ax.scatter([harness[m]], [i], s=70 * max(sc, 0.8) ** 2, facecolor=BG, edgecolor=c, linewidth=1.5, zorder=3)
        ax.scatter([gpu], [i], s=70 * max(sc, 0.8) ** 2, color=c, edgecolor=BG, linewidth=1.2, zorder=4)
        ax.text(max(gpu, harness[m]) + 0.25, i, f"{gpu:.1f}%", va="center", color=INK)
    ax.set_yticks(range(len(order)), [NAME[m] for m in order]); ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(2.5, 8); ax.set_xlabel("Prefill work saved, chat 8× (%)", color=INK2)
    h = [Line2D([], [], marker="o", linestyle="", color=INK2, markersize=7 * sc, label="GPU run"),
         Line2D([], [], marker="o", linestyle="", markerfacecolor=BG, markeredgecolor=INK2, markersize=7 * sc, label="Offline prediction")]
    ax.legend(handles=h, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    save(fig, "ablation", t)

def fig_ttft_split(t, sc):
    # where TTFT goes: queue wait, prefill, rest; mean over runs
    rows = [("Chat 7.5×", "conversation", 7.5), ("Agent 11×", "toolagent", 11)]
    fig, ax = plt.subplots(figsize=(6.4 * sc, 3.0 * sc)); style(ax, ygrid=False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    y, ticks = 0, []
    for label, tr, x in rows:
        for m in ("lru", "cape"):
            rs = sel(tr, x, m); q, p, a = mean(rs, "queue_s"), mean(rs, "prefill_s"), mean(rs, "ttft_avg_s")
            left = 0
            for v, c in zip((q, p, a - q - p), GREYS):
                ax.barh(y, v - 0.03, left=left, height=0.62, color=c)
                left += v
            ax.text(a + 0.15, y, f"{a:.2f} s", va="center", color=INK)
            ticks.append((y, f"{label}  {NAME[m]}")); y += 1
        y += 0.5
    ax.set_yticks([p for p, _ in ticks], [s for _, s in ticks]); ax.invert_yaxis()
    ax.set_xlabel("Mean TTFT (s)", color=INK2); ax.set_xlim(0, 11.5)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GREYS]
    ax.legend(h, ["Queue wait", "Prefill", "Other"], frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
    save(fig, "ttft_split", t)

for t, cfg in TARGETS.items():
    import os; os.makedirs(t, exist_ok=True)
    globals().update(THEMES[t]); COLOR = {"lru": LRU, "cape": CAPE}
    plt.rcParams.update({"font.size": cfg["font"], "font.family": FONT, "text.color": INK, "axes.facecolor": BG,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})
    for f in (fig_work_saved, fig_ttft_runs, fig_load_sweep, fig_ablation, fig_ttft_split): f(t, cfg["scale"])
print("done")
