"""Shared plot styles and illustrations for Figures 2 and 3."""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).resolve().parent
COLOR = {"TDA-90": "#0072B2", "TSFresh-771": "#E69F00", "catch22": "#009E73", "MiniRocket": "#7F7F7F",
         "TSFresh-771+TDA-90": "#0072B2", "TSFresh-771+catch22": "#009E73",
         # Figure 1 only (series and windows, not feature sets): colour-blind safe, no pink,
         # no red/green pair, and none of them is a feature-set colour
         "volatility series": "#1A1A1A", "stationary series": "#8C8C8C",
         "turbulent window": "#D55E00", "calm window": "#56B4E9"}

def diverging_tda_tsfresh():
    """Diverging map for 'topological side minus TSFresh' differences: TSFresh orange below 0,
    white at 0, TDA-90 blue above 0 -- the feature-set colours of Figs. 2-4."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("tda_tsfresh", ["#8A5A00", COLOR["TSFresh-771"], "#FFFFFF",
                                                              COLOR["TDA-90"], "#003B5C"])

def style() -> None:
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.titlelocation": "left", "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
        "axes.linewidth": 0.6, "lines.linewidth": 1.4, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"  -> figures/{name}.pdf")

FULL = {"S": "stochastic\ntrend", "V": "volatility", "T": "linear\ntrend", "R": "trend\nshift", "M": "mean\nshift",
        "Q": "variance\nshift", "P": "point\nanomaly", "C": "collective\nanomaly"}

def fig1() -> None:
    """Illustrate the construction using the series selected by experiments/select_example.py."""
    D = np.load(FIG / "data" / "fig1_data.npz")
    W = D["windows"]; z = D["volatility_z"]
    w1v, w1s = D["volatility_H0feats"][:, 0], D["stationary_H0feats"][:, 0]
    iT, iC = int(w1v.argmax()), int(w1v.argmin())                 # turbulent and calm windows
    CV, CS = COLOR["volatility series"], COLOR["stationary series"]
    CT, CC = COLOR["turbulent window"], COLOR["calm window"]
    fig = plt.figure(figsize=(6.8, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.2], hspace=0.6, wspace=0.5)
    # (a) the volatility series, its nine windows, the turbulent and the calm window
    ax = fig.add_subplot(gs[0, :])
    lo, hi_ = z.min(), z.max()
    for i, col in ((iT, CT), (iC, CC)):
        a_, b_ = W[i]; ax.axvspan(a_, b_ - 1, color=col, alpha=0.22, lw=0)
    ax.plot(np.arange(len(z)), z, color=CV, lw=0.6)
    for i, (a_, b_) in enumerate(W):
        y = lo - (0.8 if i % 2 == 0 else 1.5)
        col = CT if i == iT else CC if i == iC else "0.65"
        ax.plot([a_, b_ - 1], [y, y], color=col, lw=2.2 if i in (iT, iC) else 1.2, solid_capstyle="butt")
        ax.text((a_ + b_) / 2, y + (0.33 if i % 2 == 0 else -0.33), str(i + 1), ha="center", va="center", fontsize=5.5,
                color=col if i in (iT, iC) else "0.45")
    ax.set_ylim(lo - 2.2, hi_ + 0.3); ax.set_xlim(0, len(z) - 1)
    ax.set_xlabel("Time"); ax.set_ylabel("Standardized value")
    ax.set_title(f"a  Volatility series (GARCH) and its 9 windows: window {iT + 1} turbulent, window {iC + 1} calm", loc="left")
    # (b) delay embedding of the two windows, projected on (z_t, z_t+1)
    ax = fig.add_subplot(gs[1, 0])
    for i, col, lab in ((iT, CT, f"window {iT + 1} (turbulent)"), (iC, CC, f"window {iC + 1} (calm)")):
        P = D[f"volatility_w{i}_cloud"]; ax.scatter(P[:, 0], P[:, 1], s=5, color=col, lw=0, label=lab, zorder=3 if i == iC else 2)
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("$z_t$"); ax.set_ylabel("$z_{t+1}$")
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, markerscale=1.5, fontsize=6.5)
    ax.set_title("b  Delay embedding", loc="left")
    # (c) Rips H0 of the two windows: lifetimes = minimum-spanning-tree edge lengths
    ax = fig.add_subplot(gs[1, 1])
    for i, col in ((iT, CT), (iC, CC)):
        H0 = D[f"volatility_w{i}_H0"]; life = np.sort(H0[np.isfinite(H0[:, 1]), 1])[::-1]
        ax.plot(np.arange(1, len(life) + 1), life, color=col, lw=1.6, drawstyle="steps-mid",
                label=f"window {i + 1}: $W_1$ = {w1v[i]:.1f}")
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.4, borderaxespad=0.1)
    ax.set_xlabel("Rank of $H_0$ bar"); ax.set_ylabel("Lifetime (edge length)")
    ax.set_title("c  Rips $H_0$ of the two windows", loc="left")
    # (d) the summary in every window -> mean and std over windows, for both series
    ax = fig.add_subplot(gs[1, 2])
    x = np.arange(1, len(W) + 1)
    for v, col, lab in ((w1s, CS, "stationary class"), (w1v, CV, "volatility series")):
        ax.plot(x, v, marker="o", ms=3, color=col, lw=1.2, zorder=3)
        ax.text(9.4, v.mean() + (4.0 if lab.startswith("stationary") else -5.0),
                f"{lab}\nmean {v.mean():.1f}\nstd {v.std():.1f}", color=col, fontsize=6, va="center")
    for i, col in ((iT, CT), (iC, CC)):
        ax.scatter([i + 1], [w1v[i]], s=34, facecolor="none", edgecolor=col, lw=1.4, zorder=4)
    ax.set_xticks(x); ax.set_xlim(0.6, 9.4); ax.set_xlabel("Window"); ax.set_ylabel("$W_1$ of window $H_0$")
    ax.set_title("d  Over the windows", loc="left")
    ax.margins(y=0.15)
    save(fig, "fig1_construction")

def _separate_end_labels(ax, gap: float) -> None:
    ts = sorted([t for t in ax.texts], key=lambda t: t.get_position()[1])
    for a, b in zip(ts, ts[1:]):
        if b.get_position()[1] - a.get_position()[1] < gap:
            b.set_y(a.get_position()[1] + gap)

def _sublevel_bars(z):
    """H0 sublevel persistence of z on the path graph, elder rule; returns finite bars
    (birth, death, index of the vertex whose edge ends the bar) and the essential birth."""
    z = np.asarray(z, float); n = len(z); parent = list(range(n)); born = [None] * n
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    bars = []
    for t in np.argsort(z):
        born[t] = t
        for s in (t - 1, t + 1):
            if 0 <= s < n and born[s] is not None:
                a, b = find(t), find(s)
                if a == b:
                    continue
                young, old = (a, b) if z[a] > z[b] else (b, a)      # elder rule: larger minimum ends
                if z[young] < z[t]:
                    bars.append((z[young], z[t], t))
                parent[young] = old
    return bars, z.min()

def figprelim() -> None:
    """Figure for Section 2.2 on deterministic toy data: sublevel filtration of a short series
    with an upward outlier and a downward outlier at the global minimum, and the Vietoris-Rips
    filtration of a delay-embedded window with its diagram and the diagram of the scaled cloud."""
    from ripser import ripser
    from scipy.sparse import coo_matrix
    from scipy.spatial.distance import pdist, squareform
    CU, CD, CK = "#D55E00", "#56B4E9", "#1A1A1A"
    z = np.array([0.6, 0.2, 0.9, 0.4, 1.1, 0.7, 3.0, 0.5, 1.0, 0.3, 0.8, -2.5, 0.45, 1.2, 0.35])
    tu, td = 6, 11
    bars, ess = _sublevel_bars(z)
    # cross-check against the lower-star filtration computed by Ripser
    n = len(z); I = list(range(n)) + list(range(n - 1)); J = list(range(n)) + list(range(1, n))
    V = list(z) + [max(z[i], z[i + 1]) for i in range(n - 1)]
    dg = ripser(coo_matrix((V, (I, J)), shape=(n, n)), distance_matrix=True, maxdim=0)["dgms"][0]
    fin = np.sort(dg[np.isfinite(dg[:, 1])], axis=0)
    assert np.allclose(fin, np.sort(np.array([(b, d) for b, d, _ in bars]), axis=0))
    up = [b for b in bars if b[2] == tu][0]
    assert up[1] - up[0] >= z[tu] - max(z[tu - 1], z[tu + 1])
    z2 = z.copy(); z2[td] -= 1.0                                    # lowering the global minimum
    assert sorted((b, d) for b, d, _ in _sublevel_bars(z2)[0]) == sorted((b, d) for b, d, _ in bars)
    r = 0.75
    fig = plt.figure(figsize=(6.8, 4.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.62, wspace=1.1)
    # (a) series, threshold r, sublevel set
    ax = fig.add_subplot(gs[0, :4]); t = np.arange(n)
    ax.axhspan(z.min() - 0.6, r, color="0.93", lw=0)
    ax.axhline(r, color="0.45", lw=0.7, ls="--"); ax.text(n - 0.6, r + 0.08, "$r$", color="0.35", fontsize=7, ha="right", va="bottom")
    ax.plot(t, z, color="0.75", lw=0.8, zorder=1)
    inn = z <= r
    for i in range(n - 1):
        if inn[i] and inn[i + 1]:
            ax.plot([i, i + 1], [z[i], z[i + 1]], color=CK, lw=1.6, zorder=2)
    ax.scatter(t[inn], z[inn], s=14, color=CK, zorder=3, label=r"in the sublevel set $z_t \leq r$")
    ax.scatter(t[~inn], z[~inn], s=14, facecolor="white", edgecolor="0.55", lw=0.8, zorder=3, label="not yet entered")
    ax.scatter([tu], [z[tu]], s=40, facecolor="none", edgecolor=CU, lw=1.4, zorder=4)
    ax.scatter([td], [z[td]], s=40, facecolor="none", edgecolor=CD, lw=1.4, zorder=4)
    ax.annotate("upward outlier", (tu, z[tu]), (tu + 0.6, z[tu] - 0.1), color=CU, fontsize=6.5, va="center")
    ax.annotate("downward outlier\n(global minimum)", (td, z[td]), (td + 0.6, z[td] + 0.1), color=CD, fontsize=6.5, va="center")
    ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(z.min() - 0.5, z.max() + 0.4)
    ax.set_xlabel("Time $t$"); ax.set_ylabel("Value $z_t$ = filtration value")
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.2, borderaxespad=0.1)
    ax.set_title("a  Sublevel filtration of a series: components grow as $r$ rises", loc="left")
    # (b) H0 barcode on the same vertical scale
    bx = fig.add_subplot(gs[0, 4:], sharey=ax)
    order = sorted(bars, key=lambda b: b[0])
    for k, (b, d, tk) in enumerate(order):
        bx.plot([k, k], [b, d], color=CU if tk == tu else CK, lw=2.2 if tk == tu else 1.4, solid_capstyle="butt")
    k = len(order)
    bx.annotate("", (k, z.max() + 0.3), (k, ess), arrowprops=dict(arrowstyle="->", color=CD, lw=1.4, ls="--"))
    bx.text(k - 0.35, ess + 0.05, "essential,\nomitted", color=CD, fontsize=6.5, ha="right", va="bottom")
    bx.set_xticks([]); bx.set_xlim(-0.8, k + 0.8); bx.set_xlabel("$H_0$ bars")
    bx.tick_params(labelleft=False)
    bx.set_title("b  The upward outlier ends a long bar", loc="left")
    # (c, d) delay embedding and Rips complexes at two scales; (e) diagrams of X and 2X
    s = np.arange(36); w = np.sin(2 * np.pi * s / 11.3) + 0.08 * np.cos(2 * np.pi * s * 0.37)
    tau = 3; X = np.c_[w[:-tau], w[tau:]]
    X = np.unique(np.round(X, 6), axis=0)
    D = squareform(pdist(X))
    dgX = ripser(X, maxdim=1)["dgms"]
    h1 = dgX[1][np.argmax(dgX[1][:, 1] - dgX[1][:, 0])]
    r1 = 0.9 * h1[0]; r2 = 0.5 * (h1[0] + h1[1])
    for j, (rr, lab) in enumerate(((r1, f"c  Rips complex at scale {r1:.2f}"), (r2, f"d  At scale {r2:.2f}: a loop"))):
        cx = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        m = len(X)
        for a_ in range(m):
            for b_ in range(a_ + 1, m):
                for c_ in range(b_ + 1, m):
                    if max(D[a_, b_], D[a_, c_], D[b_, c_]) <= rr:
                        cx.fill(X[[a_, b_, c_], 0], X[[a_, b_, c_], 1], color=COLOR["TDA-90"], alpha=0.04, lw=0)
        for a_ in range(m):
            for b_ in range(a_ + 1, m):
                if D[a_, b_] <= rr:
                    cx.plot(X[[a_, b_], 0], X[[a_, b_], 1], color=COLOR["TDA-90"], lw=0.6)
        cx.scatter(X[:, 0], X[:, 1], s=7, color=CK, zorder=3)
        cx.set_aspect("equal"); cx.set_xlabel("$z_t$"); cx.set_ylabel(f"$z_{{t+{tau}}}$")
        cx.margins(0.08); cx.set_title(lab, loc="left")
    ex = fig.add_subplot(gs[1, 4:])
    f0 = dgX[0][np.isfinite(dgX[0][:, 1])]
    top = max(dgX[1][:, 1].max(), f0[:, 1].max()) * 1.1
    ex.plot([0, top], [0, top], color="0.6", lw=0.6)
    ex.scatter(f0[:, 0], f0[:, 1], s=10, marker="o", color=CK, label="$H_0$", zorder=3)
    ex.scatter(dgX[1][:, 0], dgX[1][:, 1], s=16, marker="^", color=COLOR["TDA-90"], label="$H_1$", zorder=3)
    ex.set_xlim(-0.05 * top, top); ex.set_ylim(-0.05 * top, top); ex.set_aspect("equal")
    ex.set_xlabel("Birth"); ex.set_ylabel("Death")
    ex.legend(loc="lower right", fontsize=6.5, handletextpad=0.1, borderaxespad=0.1)
    ex.set_title("e  Persistence diagram: one loop", loc="left")
    life1 = np.sort(dgX[1][:, 1] - dgX[1][:, 0])[::-1]
    print(f"  H1 lifetimes {life1.round(3)}")
    print(f"  sublevel bars {[(round(b,2), round(d,2)) for b, d, _ in order]}, essential {ess}")
    print(f"  Rips: {len(X)} points, H1 main bar {h1.round(3)}, scales {r1:.3f} {r2:.3f}")
    save(fig, "fig_prelim")
