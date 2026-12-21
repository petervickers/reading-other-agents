"""Figure 1: the three models, what each is trained on, the transfer, and the results.

(a) schematic: learning from own actions -> reading another agent, one row per model
(b) error locating h vs. steps of the other agent observed
(c) error at m=32 vs. labeled episodes for the other-observing model

Heat maps and numbers come from the saved results. The two world grids in (a) are
illustrations: true entity positions, but a hand-picked action and flip pattern.

For the AAAI kit, the saved figure draws all text as outlines (no CID fonts), has no
stroke thinner than MIN_STROKE and carries no creation metadata.

Usage:
    python -m rofm.figure_models --data <repo root that holds outputs/>
Writes outputs/figures/fig_models_v2.{pdf,png} in this repo.
"""

import argparse
from pathlib import Path

import matplotlib

from rofm.results import LABEL_COUNTS, PAPER_SEEDS, crossing, records

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 7,
        "pdf.fonttype": 42,
    }
)

BLUE, PLUM, ORANGE, GREEN = "#2B6CB0", "#8A2D6B", "#B34A12", "#17835E"  # one per model + truth
GREY = "#6E6E6E"  # lines only; all text that is not a series label is INK
INK, FAINT, RULE = "#000000", "#BBBBBB", "#E3E3E3"

G = 8
W, H = 140, 93  # drawing units; 20 units = 1 inch
EP, M_EX = 1, "16"  # example episode for the posteriors
M_REF = "32"
N_TRAIN_STEPS = r"$2\times10^4$"

C1L, C1R = 19, 73  # phase 1 column
C2L = 77.5  # phase 2 column
RH = 13.4  # row height
BW1, BW2 = 24, 32  # model box widths
HS = 10.2  # heat map size
MIN_STROKE = 0.55  # pt; stays above 0.5 pt when the paper scales the figure to 0.94


# ---------------------------------------------------------------- data
def load(data: Path, seeds=PAPER_SEEDS) -> dict:
    res = data / "outputs" / "results"
    runs = records(res, "other_agent/other_agent_N20000_seed{s}.json", seeds)
    readout = records(res, "map_readout_seed{s}.json", seeds)
    amort = {}
    for count in LABEL_COUNTS:
        rows = records(res, f"amortised/amortised_L{count}_seed{{s}}.json", seeds)
        amort[count] = np.array([row["err"][M_REF] for row in rows])
    ds = np.load(data / "outputs" / "datasets" / "env3_p1.0_test.npz")
    run = runs[0]
    resp = run["responsive_set"]
    return {
        "pos": [tuple(int(v) for v in p) for p in ds["entity_positions"]],
        "resp": resp,
        "flip_map": np.load(res / f"flip_map_A_seed{seeds[0]}.npy"),
        "h": divmod(run["h_examples"][EP], G),
        "post": {k: np.array(run["clone_examples"][k][M_EX][EP]).reshape(G, G) for k in ("A", "B")},
        "runs": runs,
        "amort": amort,
        "n_exact": sum(r["map_err"] == 0 for r in readout),
        "n_readout": len(readout),
    }


def mean_err(runs, key, m):
    return float(np.mean([r["clone"][key][m]["err"] for r in runs]))


def label_crossing(amort, target):
    """L at which the mean error of g first reaches `target` (log-linear interpolation)."""
    return crossing({L: float(values.mean()) for L, values in amort.items()}, target)


def match_text(cross):
    if cross is None:
        return "No match in\ntested range"
    if cross == LABEL_COUNTS[0]:
        return f"Matches by\n{cross:.0f} labels"
    labels = "$10^4$" if 9500 <= cross < 10500 else f"{cross:,.0f}"
    return f"Matches self-active\nafter ≈{labels} labels"


# ---------------------------------------------------------------- drawing helpers
def box(ax, x, y, w, h, color, dashed=False, fill="white", lw=0.9):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=1.2",
            fc=fill,
            ec=color,
            lw=lw,
            ls=(0, (3, 2)) if dashed else "-",
        )
    )


def arrow(ax, x0, y0, x1, y1, color=INK, lw=0.9):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, shrinkA=0, shrinkB=0
        )
    )


def txt(ax, x, y, s, **kw):
    kw.setdefault("va", "top")
    kw.setdefault("ha", "left")
    kw.setdefault("color", INK)
    return ax.text(x, y, s, **kw)


def grid(ax, x, y, s):
    c = s / G
    for k in range(G + 1):
        ax.plot([x, x + s], [y + k * c] * 2, color="#DDDDDD", lw=0.4, zorder=1)
        ax.plot([x + k * c] * 2, [y, y + s], color="#DDDDDD", lw=0.4, zorder=1)
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec="#999999", lw=0.6, zorder=2))
    return c


def cell(x, y, c, col, row):
    return x + (col + 0.5) * c, y + (row + 0.5) * c


def entities(ax, x, y, c, pos, flipped):
    for i, p in enumerate(pos):
        ax.add_patch(Circle(cell(x, y, c, *p), 0.38 * c, fc=INK if i in flipped else "white", ec=INK, lw=0.6, zorder=4))


def star(ax, x, y, ms):
    ax.plot([x], [y], marker="*", ms=ms, mfc="white", mec=INK, mew=0.6, ls="none", zorder=6)


def heat(ax, x, y, s, arr, cmap, vmax, goal=None, true_pos=None):
    """arr is indexed [col, row]."""
    ax.imshow(
        arr.T,
        extent=(x, x + s, y, y + s),
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        zorder=2,
        interpolation="nearest",
        aspect="auto",
    )
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec="#999999", lw=0.6, zorder=3))
    c = s / G
    if goal is not None:
        star(ax, *cell(x, y, c, *goal), ms=5.5)
    if true_pos is not None:
        ax.add_patch(Circle(cell(x, y, c, *true_pos), 0.62 * c, fc="none", ec="white", lw=1.4, zorder=4))
        ax.add_patch(Circle(cell(x, y, c, *true_pos), 0.62 * c, fc="none", ec=INK, lw=0.6, zorder=5))


# ---------------------------------------------------------------- (a) worlds
def worlds(ax, d):
    pos = d["pos"]
    txt(ax, 0.8, H - 0.6, "(a)", fontsize=9, weight="bold")
    txt(ax, C1L, H - 0.6, "Learning from its own actions", fontsize=8.5, weight="bold")
    txt(ax, C2L, H - 0.6, "Reading another agent", fontsize=8.5, weight="bold")
    gy, gs = H - 17.6, 13
    tx = gs + 3

    # phase 1: the agent's own action is visible
    gx = C1L + 0.5
    c = grid(ax, gx, gy, gs)
    act = (5, 3)
    axx, ayy = cell(gx, gy, c, *act)
    ax.add_patch(Circle((axx, ayy), 1.8 * c, fc=BLUE, alpha=0.10, ec=BLUE, lw=0.5, ls=(0, (2, 1.5)), zorder=3))
    entities(ax, gx, gy, c, pos, flipped={1, 5, 7})
    ax.add_patch(Rectangle((axx - 0.3 * c, ayy - 0.3 * c), 0.6 * c, 0.6 * c, fc=BLUE, ec="none", zorder=5))
    txt(ax, axx + 0.45 * c, ayy, "$c$", color=BLUE, fontsize=8, va="center", zorder=6)
    txt(
        ax,
        C1L + tx,
        gy + gs + 0.2,
        "The agent acts at a cell $c$ (or does\n"
        "nothing) and sees which of 8 entities\n"
        "flip ($\\Delta s$), never where they are.\n"
        "4 respond to nearby actions; 4 flip\n"
        "at random.",
        fontsize=6.6,
        linespacing=1.15,
    )
    txt(
        ax,
        C1L + tx,
        gy + 2.0,
        f"Data: {N_TRAIN_STEPS} own steps, no labels",
        fontsize=6.8,
        color=BLUE,
        weight="bold",
    )
    txt(ax, gx, gy - 0.5, "\u25cf flipped   \u25cb not flipped   \u25a0 action", fontsize=6, color=INK)

    # phase 2: actions and goal are hidden
    gx = C2L + 0.5
    c = grid(ax, gx, gy, gs)
    h = d["h"]
    for dc, dr in [(0.1, 1.1), (-1.1, 0.2), (1.1, -0.7), (-0.8, 1.0), (1.2, 0.9)]:
        px, py = cell(gx, gy, c, h[0] + dc, h[1] + dr)
        ax.add_patch(
            Rectangle(
                (px - 0.26 * c, py - 0.26 * c),
                0.52 * c,
                0.52 * c,
                fc="none",
                ec=GREY,
                lw=0.6,
                ls=(0, (1.5, 1)),
                zorder=3,
            )
        )
    entities(ax, gx, gy, c, pos, flipped={1, 5, 6})
    hx, hy = cell(gx, gy, c, *h)
    star(ax, hx, hy, ms=7)
    txt(ax, hx + 0.6 * c, hy, "$h$", fontsize=8, va="center", zorder=6)
    txt(
        ax,
        C2L + tx,
        gy + gs + 0.2,
        "Another agent (a copy of the first) aims at a\n"
        "hidden goal $h$; each of its actions lands near $h$.\n"
        "The observer sees only the flips $\\Delta s_{1:m}$ from\n"
        "$m$ steps: no actions $a$ nor goal $h$. Task: find $h$.",
        fontsize=6.6,
        linespacing=1.15,
    )
    txt(ax, C2L + tx, gy + 2.0, "The self-trained models get no new training", fontsize=6.8, weight="bold")
    txt(ax, gx, gy - 0.5, "\u2606 hidden goal   \u25a1 unseen action", fontsize=6, color=INK)

    return gy - 3.8


# ---------------------------------------------------------------- (a) model rows
def rows(ax, d, top):
    pos, h, resp = d["pos"], d["h"], d["resp"]
    err_a, err_true = mean_err(d["runs"], "A", M_REF), mean_err(d["runs"], "D_prime", M_REF)
    chance = d["runs"][0]["chance_err"]
    cmap_b = plt.get_cmap("Blues")
    cmap_p = LinearSegmentedColormap.from_list("plum", ["#FFFFFF", PLUM])
    x_map1 = C1L + BW1 + 3.2
    x_note1 = x_map1 + HS + 0.9
    x_map2 = C2L + BW2 + 3.2
    x_note2 = x_map2 + HS + 0.9

    tops = [top - k * RH for k in range(3)]
    for yt, name, col, sub in zip(
        tops,
        ("Self-active", "Self-passive", "Other-observing"),
        (BLUE, PLUM, ORANGE),
        (
            "Sees its own action\nand flips",
            "Blind to its own\naction, sees flips",
            "Learns from another\nagent's flips, with\nits goal as label",
        ),
        strict=True,
    ):
        txt(ax, 0.8, yt - 2.0, name, fontsize=8, weight="bold", color=col)
        txt(ax, 0.8, yt - 5.4, sub, fontsize=6.4, color=INK, linespacing=1.2)

    def transfer(ym, col):
        arrow(ax, C1R + 0.2, ym, C2L - 0.4, ym, color=col, lw=1.2)
        txt(ax, (C1R + C2L) / 2, ym + 1.8, "freeze", ha="center", va="center", fontsize=6, color=col)

    # ---- self-active
    yt = tops[0]
    yb, ym = yt - RH, yt - RH / 2
    box(ax, C1L, yb + 0.8, BW1, RH - 1.6, BLUE, lw=1.1)
    txt(ax, C1L + BW1 / 2, yt - 1.7, r"$p_\theta(\Delta s_i \mid a)$", ha="center", fontsize=9.5, color=BLUE)
    txt(
        ax,
        C1L + BW1 / 2,
        yt - 6.4,
        "predicts each entity's flip\nfrom its own action $a=(u,c)$",
        ha="center",
        fontsize=6.4,
        linespacing=1.2,
    )
    arrow(ax, C1L + BW1 + 0.4, ym, x_map1 - 0.5, ym, color=BLUE)
    # learned maps of the four responsive entities, ringed at the true positions
    s = (HS - 0.4) / 2
    vmax = d["flip_map"][:, resp].max() if resp else 1.0
    for k, e in enumerate(resp):
        mx = x_map1 + (k % 2) * (s + 0.4)
        my = ym - HS / 2 + (1 - k // 2) * (s + 0.4)
        heat(ax, mx, my, s, d["flip_map"][:, e].reshape(G, G), cmap_b, vmax, true_pos=pos[e])
    txt(
        ax,
        x_note1,
        yt - 1.2,
        "Learned flip maps,\none per entity it\ncan affect (\u25cb true\n"
        f"position). Exact in\n{d['n_exact']}/{d['n_readout']} seeds.",
        fontsize=6.4,
        linespacing=1.15,
    )
    transfer(ym, BLUE)
    box(ax, C2L, yb + 0.8, BW2, RH - 1.6, BLUE, fill="#EEF4FB", lw=1.1)
    txt(
        ax,
        C2L + BW2 / 2,
        yt - 1.1,
        r"frozen $p_\theta$, tried at every cell $c$",
        ha="center",
        fontsize=7,
        color=BLUE,
    )
    txt(
        ax,
        C2L + BW2 / 2,
        yt - 4.0,
        r"$p(h|\Delta s_{1:m})\propto\prod_t\sum_c p(c|h)\prod_i p_\theta(\Delta s_{t,i}|c)$",
        ha="center",
        fontsize=6.4,
    )
    txt(
        ax,
        C2L + BW2 / 2,
        yt - 7.95,
        "\u201cWhere would I have had to act\nto cause these flips?\u201d",
        ha="center",
        fontsize=6.4,
        linespacing=1.2,
        style="italic",
    )
    arrow(ax, C2L + BW2 + 0.4, ym, x_map2 - 0.5, ym, color=BLUE)
    heat(ax, x_map2, ym - HS / 2, HS, d["post"]["A"], cmap_b, d["post"]["A"].max(), goal=h)
    txt(
        ax,
        x_note2,
        yt - 1.2,
        f"One episode, $m$={M_EX}.\nMean error at\n$m$={M_REF}: {err_a:.2f} cells\n"
        f"(true probabilities\n{err_true:.2f}).",
        fontsize=6.4,
        linespacing=1.15,
    )

    # ---- self-passive
    yt = tops[1]
    yb, ym = yt - RH, yt - RH / 2
    box(ax, C1L, yb + 0.8, BW1, RH - 1.6, PLUM, lw=1.1)
    txt(ax, C1L + BW1 / 2, yt - 1.7, r"$p_\phi(\Delta s_i)$", ha="center", fontsize=9.5, color=PLUM)
    txt(
        ax,
        C1L + BW1 / 2,
        yt - 6.4,
        "same architecture and steps,\nbut the action is withheld",
        ha="center",
        fontsize=6.4,
        linespacing=1.2,
    )
    arrow(ax, C1L + BW1 + 0.4, ym, x_map1 - 0.5, ym, color=PLUM)
    txt(
        ax,
        x_map1,
        ym,
        "Learns only how often\neach entity flips. With\nno action to link flips\nto, it learns no map.",
        va="center",
        fontsize=6.4,
        linespacing=1.15,
    )
    transfer(ym, PLUM)
    box(ax, C2L, yb + 0.8, BW2, RH - 1.6, PLUM, fill="#F7EDF4", lw=1.1)
    txt(ax, C2L + BW2 / 2, yt - 2.0, r"frozen $p_\phi$, same scoring", ha="center", fontsize=7, color=PLUM)
    txt(
        ax,
        C2L + BW2 / 2,
        yt - 5.4,
        "$p_\\phi$ does not depend on $c$, so every\ncandidate goal explains the flips\nequally well",
        ha="center",
        fontsize=6.4,
        linespacing=1.2,
    )
    arrow(ax, C2L + BW2 + 0.4, ym, x_map2 - 0.5, ym, color=PLUM)
    heat(ax, x_map2, ym - HS / 2, HS, d["post"]["B"], cmap_p, d["post"]["A"].max(), goal=h)
    txt(
        ax,
        x_note2,
        ym,
        f"Flat posterior:\nchance\n(\u2248{chance:.1f} cells)",
        va="center",
        fontsize=6.4,
        linespacing=1.15,
    )

    # ---- other-observing
    yt = tops[2]
    yb, ym = yt - RH, yt - RH / 2
    w_none = 0.8 * (C1R - C1L)
    box(ax, C1L, yb + 0.8, w_none, RH - 1.6, FAINT, dashed=True)
    txt(
        ax,
        C1L + w_none / 2,
        ym,
        "No experience of its own actions or\nworld flips before the other agent.",
        ha="center",
        va="center",
        fontsize=7,
        color=INK,
        linespacing=1.25,
    )
    box(ax, C2L, yb + 0.8, BW2, RH - 1.6, ORANGE, fill="#FDF1EA", lw=1.1)
    txt(
        ax,
        C2L + BW2 / 2,
        yt - 1.7,
        r"$p_\psi(h \mid \Delta s_{1:m})$",
        ha="center",
        fontsize=9.5,
        color=ORANGE,
    )
    txt(
        ax,
        C2L + BW2 / 2,
        yt - 6.4,
        "a new model, trained on the other\nagent's flips with the true $h$ as label",
        ha="center",
        fontsize=6.4,
        linespacing=1.2,
    )
    arrow(ax, C2L + BW2 + 0.4, ym, x_map2 - 0.5, ym, color=ORANGE)
    L_star = label_crossing(d["amort"], mean_err(d["runs"], "A", M_REF))
    txt(ax, x_map2, ym, match_text(L_star), va="center", fontsize=6.4, linespacing=1.15)
    return tops[2] - RH


# ---------------------------------------------------------------- (b), (c) results
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ax.spines.values():
        s.set_color("#AAAAAA"), s.set_linewidth(0.6)
    ax.tick_params(labelsize=6.2, color="#AAAAAA", width=0.6, length=2.5, pad=1.5)
    ax.grid(axis="y", color=RULE, lw=0.5)
    ax.set_axisbelow(True)


def plot_steps(ax, d):
    runs, chance = d["runs"], d["runs"][0]["chance_err"]
    ms = sorted(runs[0]["clone"]["A"], key=int)
    x = np.array([int(m) for m in ms])
    ax.axhline(chance, color=FAINT, lw=0.7, zorder=1)
    ax.text(x[0], chance + 0.05, "Chance", color=INK, fontsize=6.2)
    for key, col, ls in (("B", PLUM, (0, (1, 1.2))), ("D_prime", GREEN, (0, (4, 1.5))), ("A", BLUE, "-")):
        e = np.array([[r["clone"][key][m]["err"] for m in ms] for r in runs])
        ax.fill_between(x, e.mean(0) - e.std(0), e.mean(0) + e.std(0), color=col, alpha=0.15, lw=0)
        ax.plot(x, e.mean(0), color=col, ls=ls, lw=1.4)
    ax.axvline(int(M_REF), color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.text(int(M_REF) * 1.07, 2.5, f"$m$={M_REF},\nused in (c)", fontsize=6.2, color=INK, va="center")
    ax.text(4, 2.86, "Self-passive", color=PLUM, fontsize=6.6, ha="center")
    for y, label, col, ls in (
        (1.57, "Self-active (0 labels)", BLUE, "-"),
        (1.29, "True per-entity probabilities", GREEN, (0, (4, 1.5))),
    ):
        ax.plot([1.03, 1.42], [y, y], color=col, lw=1.4, ls=ls)
        ax.text(1.55, y, label, color=col, fontsize=6.6, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_xlim(x[0] * 0.92, x[-1] * 1.08)
    ax.set_ylim(0.8, 3.35)
    ax.set_xlabel("Steps of the other agent observed, $m$", fontsize=6.8, labelpad=1.5)
    ax.set_ylabel("Error locating $h$ (cells)", fontsize=6.8, labelpad=2)


def plot_labels(ax, d):
    runs, am = d["runs"], d["amort"]
    chance = runs[0]["chance_err"]
    a, t = mean_err(runs, "A", M_REF), mean_err(runs, "D_prime", M_REF)
    Ls = np.array(list(am))
    ax.axhline(chance, color=FAINT, lw=0.7, zorder=1)
    ax.text(Ls[0], chance + 0.05, "Chance", color=INK, fontsize=6.2)
    ax.axhline(a, color=BLUE, lw=1.3)
    ax.axhline(t, color=GREEN, lw=1.3, ls=(0, (4, 1.5)))
    ax.text(Ls[0], a + 0.05, "Self-active: frozen (0 labels)", color=BLUE, fontsize=6.6)
    ax.text(Ls[0], t - 0.06, "True per-entity probabilities: nothing trained", color=GREEN, fontsize=6.6, va="top")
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
    cross = label_crossing(am, a)
    if cross is not None and cross > Ls[0]:
        ax.axvline(cross, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.text(cross * 0.85, 2.5, f"$L^*\\approx${cross / 1e3:.1f}k", fontsize=6.6, ha="right", va="center")
    stuck = int((am[Ls[-1]] > chance - 0.2).sum())
    ax.text(
        Ls[-1] * 0.78,
        2.9,
        f"{stuck}/{len(am[Ls[-1]])} seeds stay\nat chance",
        fontsize=6.2,
        color=ORANGE,
        ha="right",
        va="center",
    )
    ax.text(320, 2.45, "Other-observing", fontsize=6.6, color=ORANGE, ha="center", va="center")
    ax.set_xscale("log")
    ax.set_xlim(Ls[0] * 0.8, Ls[-1] * 1.25)
    ax.set_ylim(1.2, 3.35)
    ax.set_xlabel("Labeled episodes of the other agent used to train it, $L$", fontsize=6.8, labelpad=1.5)
    ax.set_ylabel(f"Error locating $h$ at $m$={M_REF}", fontsize=6.8, labelpad=2)


def build(d):
    fig = plt.figure(figsize=(W / 20, H / 20))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H)
    ax.axis("off")
    bottom = rows(ax, d, worlds(ax, d))
    ax.plot([1, W - 1], [bottom - 0.3] * 2, color="#CCCCCC", lw=0.6)
    y_title = bottom - 1.0
    txt(ax, 0.8, y_title, "(b)", fontsize=9, weight="bold")
    txt(ax, 6, y_title - 0.15, "Both self-trained models, as more steps are watched", fontsize=7.6)
    txt(ax, 72, y_title, "(c)", fontsize=9, weight="bold")
    txt(
        ax,
        77.2,
        y_title - 0.15,
        "Only the other-observing model is trained here",
        fontsize=7.8,
        color=ORANGE,
        weight="bold",
    )
    ph = (y_title - 3.8) - 7.6
    for fn, x0 in ((plot_steps, 8), (plot_labels, 79)):
        sub = fig.add_axes([x0 / W, 7.6 / H, 59 / W, ph / H])
        style(sub)
        fn(sub, d)
    return fig


def conform(fig):
    """Apply the author kit's rules for illustrations, after all artists exist."""
    fig.canvas.draw()  # creates tick labels and tick marks
    for line in fig.findobj(Line2D):
        if 0 < line.get_linewidth() < MIN_STROKE:
            line.set_linewidth(MIN_STROKE)
        if line.get_marker() not in ("None", "", None) and 0 < line.get_markeredgewidth() < MIN_STROKE:
            line.set_markeredgewidth(MIN_STROKE)
    for patch in fig.findobj(Patch):
        if 0 < patch.get_linewidth() < MIN_STROKE:
            patch.set_linewidth(MIN_STROKE)
    for text in fig.findobj(Text):  # any path effect makes text draw as outlines
        text.set_path_effects([patheffects.Normal()])
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT, help="repo root that holds outputs/")
    ap.add_argument("--seeds", type=int, nargs="+", default=PAPER_SEEDS)
    args = ap.parse_args()
    d = load(args.data, args.seeds)
    fig = conform(build(d))
    out = ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        meta = {"Creator": None, "Producer": None, "CreationDate": None} if ext == "pdf" else None
        fig.savefig(out / f"fig_models_v2.{ext}", dpi=300, metadata=meta)
    print("wrote", out / "fig_models_v2.pdf", f"({W / 20:.2f} x {H / 20:.2f} in)")


if __name__ == "__main__":
    main()
