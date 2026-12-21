"""Figure 1 as used in the submission: fewer words than rofm/figure_models.py, no text below 9 pt.

Drawn at its printed size (width=0.94\\textwidth, the same height as rofm/figure_models.py),
so font sizes here are the sizes on the page and 1 drawing unit = 1 pt.  Sub- and
superscripts inside maths are smaller, as they are in the body text.

Usage:
    python scripts/09_fig_models.py
Writes outputs/figures/fig_models_compact.{pdf,png}.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from rofm import figure_models as fm
from rofm.results import PAPER_SEEDS

ROOT = Path(__file__).resolve().parents[1]

BLUE, PLUM, ORANGE, GREEN = fm.BLUE, fm.PLUM, fm.ORANGE, fm.GREEN
INK, GREY, FAINT, G = fm.INK, fm.GREY, fm.FAINT, fm.G

W, H = 474.0, 315.0  # 0.94 x 7.0 in by 0.94 x 4.65 in, in points
MIN_PT = 9.0
NAME_W = 84  # left edge of the training column
T_BOX = (NAME_W, 78)  # x, width of the training model box
X_MAP1 = 172
X_P2 = 262  # left edge of the reading column
R_BOX = (X_P2, 98)
X_MAP2 = 370
RH = 42  # row height
MAP = 36


def txt(ax, x, y, s, size=MIN_PT, **kw):
    return fm.txt(ax, x, y, s, fontsize=size, **kw)


def worlds(ax, d):
    pos, h = d["pos"], d["h"]
    txt(ax, 1, H - 1, "(a)", 11, weight="bold")
    txt(ax, NAME_W, H - 1, "Learning from its own actions", 10, weight="bold")
    txt(ax, X_P2, H - 1, "Reading another agent", 10, weight="bold")
    s, gy = 50, H - 67

    gx = NAME_W
    c = fm.grid(ax, gx, gy, s)
    ax_, ay_ = fm.cell(gx, gy, c, 5, 3)
    fm.entities(ax, gx, gy, c, pos, flipped={1, 5, 7})
    ax.add_patch(Rectangle((ax_ - 0.34 * c, ay_ - 0.34 * c), 0.68 * c, 0.68 * c, fc=BLUE, ec="none", zorder=5))
    txt(
        ax,
        gx + s + 6,
        gy + s - 1,
        "Acts at a cell and sees\nwhich entities flip,\nnot where they are.",
        linespacing=1.15,
    )
    txt(ax, gx + s + 6, gy + 11, "$2\\times10^4$ steps, no labels", color=BLUE, weight="bold")

    gx = X_P2
    c = fm.grid(ax, gx, gy, s)
    for dc, dr in [(0.1, 1.1), (-1.1, 0.2), (1.1, -0.7), (-0.8, 1.0), (1.2, 0.9)]:
        px, py = fm.cell(gx, gy, c, h[0] + dc, h[1] + dr)
        ax.add_patch(
            Rectangle(
                (px - 0.3 * c, py - 0.3 * c),
                0.6 * c,
                0.6 * c,
                fc="none",
                ec=GREY,
                lw=0.6,
                ls=(0, (1.5, 1)),
                zorder=3,
            )
        )
    fm.entities(ax, gx, gy, c, pos, flipped={1, 5, 6})
    fm.star(ax, *fm.cell(gx, gy, c, *h), ms=8)
    txt(
        ax,
        gx + s + 6,
        gy + s - 1,
        "Another agent (a copy of the\nfirst) aims at a hidden goal $h$.\n"
        "Only its flips $\\Delta s$ are seen:\nno actions $a$ nor goal $h$.",
        linespacing=1.1,
    )
    txt(ax, W - 1, gy - 2, "Task: find $h$", weight="bold", ha="right")

    txt(ax, NAME_W, gy - 2, "● flipped   ○ not flipped   ■ action")
    txt(ax, X_P2, gy - 2, "☆ hidden goal   □ unseen action")
    return gy - 17


def rows(ax, d, top):
    pos, h, resp = d["pos"], d["h"], d["resp"]
    err_a = fm.mean_err(d["runs"], "A", fm.M_REF)
    err_true = fm.mean_err(d["runs"], "D_prime", fm.M_REF)
    chance = d["runs"][0]["chance_err"]
    cmap_b = plt.get_cmap("Blues")
    cmap_p = LinearSegmentedColormap.from_list("plum", ["#FFFFFF", PLUM])
    tops = [top - k * RH for k in range(3)]
    for yt, name, col, sub in zip(
        tops,
        ("Self-active", "Self-passive", "Other-observing"),
        (BLUE, PLUM, ORANGE),
        ("Sees action", "No action", "Goal labels"),
        strict=True,
    ):
        txt(ax, 1, yt - 8, name, 10, weight="bold", color=col)
        txt(ax, 1, yt - 22, sub)

    def model(x, w, yt, formula, col, fill="white", note=None):
        fm.box(ax, x, yt - RH + 3, w, RH - 6, col, fill=fill, lw=1.1)
        mid = yt - RH / 2
        if note is None:
            txt(ax, x + w / 2, mid, formula, 11.5, ha="center", va="center", color=col)
        else:
            txt(ax, x + w / 2, mid + 7.5, formula, 10.5, ha="center", va="center", color=col)
            txt(ax, x + w / 2, mid - 8.5, note, ha="center", va="center")

    def link(x0, x1, y, col):
        fm.arrow(ax, x0, y, x1, y, color=col, lw=1.1)

    x_note1 = X_MAP1 + MAP + 4
    for yt, col, formula in (
        (tops[0], BLUE, r"$p_\theta(\Delta s_i \mid a)$"),
        (tops[1], PLUM, r"$p_\phi(\Delta s_i)$"),
    ):
        mid = yt - RH / 2
        model(*T_BOX, yt, formula, col)
        link(sum(T_BOX) + 1, X_MAP1 - 2, mid, col)
        link(X_P2 - 24, X_P2 - 2, mid, col)
        txt(ax, X_P2 - 14, mid + 7, "freeze", ha="center", va="center", color=col)

    # self-active
    yt, mid = tops[0], tops[0] - RH / 2
    s = (MAP - 1.5) / 2
    vmax = d["flip_map"][:, resp].max() if resp else 1.0
    for k, e in enumerate(resp):
        fm.heat(
            ax,
            X_MAP1 + (k % 2) * (s + 1.5),
            mid - MAP / 2 + (1 - k // 2) * (s + 1.5),
            s,
            d["flip_map"][:, e].reshape(G, G),
            cmap_b,
            vmax,
            true_pos=pos[e],
        )
    txt(ax, x_note1, mid, "Maps", va="center")
    model(*R_BOX, yt, r"$p(h \mid \Delta s_{1:m})$", BLUE, "#EEF4FB", "invert $p_\\theta$")
    link(sum(R_BOX) + 1, X_MAP2 - 2, mid, BLUE)
    fm.heat(ax, X_MAP2, mid - MAP / 2, MAP, d["post"]["A"], cmap_b, d["post"]["A"].max(), goal=h)
    txt(
        ax,
        X_MAP2 + MAP + 5,
        mid,
        f"{err_a:.2f} cells off\nat $m$={fm.M_REF}\n(true: {err_true:.2f})",
        va="center",
        linespacing=1.1,
    )

    # self-passive
    yt, mid = tops[1], tops[1] - RH / 2
    txt(ax, X_MAP1, mid, "No map", va="center")
    model(*R_BOX, yt, r"$p(h \mid \Delta s_{1:m})$", PLUM, "#F7EDF4", "from $p_\\phi$: flat")
    link(sum(R_BOX) + 1, X_MAP2 - 2, mid, PLUM)
    fm.heat(ax, X_MAP2, mid - MAP / 2, MAP, d["post"]["B"], cmap_p, d["post"]["A"].max(), goal=h)
    txt(ax, X_MAP2 + MAP + 5, mid, f"Chance\n({chance:.1f} cells)", va="center", linespacing=1.1)

    # other-observing
    yt, mid = tops[2], tops[2] - RH / 2
    w_none = 170
    fm.box(ax, NAME_W, yt - RH + 3, w_none, RH - 6, FAINT, dashed=True)
    txt(
        ax,
        NAME_W + w_none / 2,
        mid,
        "No experience of its own actions or\nworld flips before the other agent.",
        ha="center",
        va="center",
        linespacing=1.15,
    )
    model(*R_BOX, yt, r"$p_\psi(h \mid \Delta s_{1:m})$", ORANGE, "#FDF1EA", "trained on $h$")
    link(sum(R_BOX) + 1, X_MAP2 - 2, mid, ORANGE)
    cross = fm.label_crossing(d["amort"], err_a)
    txt(ax, X_MAP2, mid, fm.match_text(cross), va="center", linespacing=1.15)
    return tops[2] - RH


def small_style(ax):
    fm.style(ax)
    ax.tick_params(labelsize=MIN_PT, pad=1)


def plot_steps(ax, d):
    runs, chance = d["runs"], d["runs"][0]["chance_err"]
    ms = sorted(runs[0]["clone"]["A"], key=int)
    x = np.array([int(m) for m in ms])
    ax.axhline(chance, color=FAINT, lw=0.8, zorder=1)
    for key, col, ls in (("B", PLUM, (0, (1, 1.2))), ("D_prime", GREEN, (0, (4, 1.5))), ("A", BLUE, "-")):
        e = np.array([[r["clone"][key][m]["err"] for m in ms] for r in runs])
        ax.fill_between(x, e.mean(0) - e.std(0), e.mean(0) + e.std(0), color=col, alpha=0.15, lw=0)
        ax.plot(x, e.mean(0), color=col, ls=ls, lw=1.4)
    ax.text(2.6, 2.97, "Self-passive (at chance)", color=PLUM, fontsize=MIN_PT, va="top")
    for y, label, col, ls in ((1.62, "Self-active", BLUE, "-"), (1.12, "True probs.", GREEN, (0, (4, 1.5)))):
        ax.plot([1.03, 1.55], [y, y], color=col, lw=1.4, ls=ls)
        ax.text(1.75, y, label, color=col, fontsize=MIN_PT, va="center")
    ax.axvline(int(fm.M_REF), color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_xlim(x[0] * 0.92, x[-1] * 1.08)
    ax.set_ylim(0.8, 3.3)
    ax.set_yticks([1, 2, 3])
    ax.set_xlabel("Steps observed, $m$", fontsize=MIN_PT, labelpad=1)
    ax.set_ylabel("Error (cells)", fontsize=MIN_PT, labelpad=1)


def plot_labels(ax, d):
    runs, am = d["runs"], d["amort"]
    chance = runs[0]["chance_err"]
    a, t = fm.mean_err(runs, "A", fm.M_REF), fm.mean_err(runs, "D_prime", fm.M_REF)
    Ls = np.array(list(am))
    ax.axhline(chance, color=FAINT, lw=0.8, zorder=1)
    ax.axhline(a, color=BLUE, lw=1.3)
    ax.axhline(t, color=GREEN, lw=1.3, ls=(0, (4, 1.5)))
    ax.text(Ls[0], a - 0.07, "Self-active: frozen", color=BLUE, fontsize=MIN_PT, va="top")
    for L in Ls:
        ax.scatter(np.full(len(am[L]), L), am[L], s=9, color=ORANGE, alpha=0.5, lw=0, zorder=3)
    ax.plot(
        Ls,
        [np.median(am[L]) for L in Ls],
        color=ORANGE,
        lw=1.4,
        marker="o",
        ms=3.5,
        mec="white",
        mew=0.6,
        zorder=4,
    )
    cross = fm.label_crossing(am, a)
    if cross is not None and cross > Ls[0]:
        ax.axvline(cross, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.text(cross * 0.8, 2.55, f"$L^*\\approx${cross / 1e3:.1f}k", fontsize=MIN_PT, ha="right", va="center")
    stuck = int((am[Ls[-1]] > chance - 0.2).sum())
    ax.text(
        Ls[-1] * 0.75,
        2.8,
        f"{stuck}/{len(am[Ls[-1]])} seeds\nat chance",
        fontsize=MIN_PT,
        color=ORANGE,
        ha="right",
        va="center",
        linespacing=1.1,
    )
    ax.text(110, 2.04, "Other-observing", fontsize=MIN_PT, color=ORANGE, va="center")
    ax.set_xscale("log")
    ax.set_xlim(Ls[0] * 0.8, Ls[-1] * 1.25)
    ax.set_ylim(0.95, 3.3)
    ax.set_yticks([1, 2, 3])
    ax.set_xlabel("Labeled episodes, $L$", fontsize=MIN_PT, labelpad=1)
    ax.set_ylabel(f"Error at $m$={fm.M_REF}", fontsize=MIN_PT, labelpad=1)


def build(d):
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H)
    ax.axis("off")
    bottom = rows(ax, d, worlds(ax, d))
    ax.plot([1, W - 1], [bottom] * 2, color="#CCCCCC", lw=0.6)
    y_title = bottom - 2
    txt(ax, 1, y_title, "(b)", 11, weight="bold")
    txt(ax, 20, y_title - 1, "Self-trained models", 10)
    txt(ax, 246, y_title, "(c)", 11, weight="bold")
    txt(ax, 265, y_title - 1, "Only other-observing is trained", 10, color=ORANGE, weight="bold")
    y0, y1 = 29, y_title - 15
    for fn, x0 in ((plot_steps, 27), (plot_labels, 272)):
        sub = fig.add_axes([x0 / W, y0 / H, 197 / W, (y1 - y0) / H])
        small_style(sub)
        fn(sub, d)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=PAPER_SEEDS)
    d = fm.load(ROOT, parser.parse_args().seeds)
    fig = fm.conform(build(d))
    out = ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        meta = {"Creator": None, "Producer": None, "CreationDate": None} if ext == "pdf" else None
        fig.savefig(out / f"fig_models_compact.{ext}", dpi=300, metadata=meta)
    print("wrote", out / "fig_models_compact.pdf", f"({W / 72:.2f} x {H / 72:.2f} in)")


if __name__ == "__main__":
    main()
