"""The paper's panels: Fig. 2 (error against epsilon), Fig. 3 (error and delta against the number of iterations),
Fig. 4 (delta against T under each accounting), Figs. 5-6 (the embeddings and their Shepard plot) and Fig. 7 (the error
of each direction)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STYLE = {"LDP": ("o-", "blue"), "D-DP-PM": ("s-", "red"), "LDP-PM": ("^-", "green"),
         "LDP-PM (certified)": ("^--", "green")}


def panel(curves, eps, path, legend):
    """A Fig. 2 panel: curves [(label, errors)] against epsilon on a log x axis, the error from 0 to 1."""
    plt.figure(figsize=(10, 6))
    for label, ys in curves:
        fmt, color = STYLE[label]
        plt.semilogx(eps, ys, fmt, label=label, color=color, linewidth=3.5)
    plt.xlabel("Epsilon", fontsize=25)
    plt.ylabel("Error", fontsize=25)
    plt.tick_params(axis="both", labelsize=20)
    plt.grid(True, which="both", ls="-")
    plt.ylim(-0.05, 1.05)
    if legend:
        plt.legend(fontsize=20)
    plt.tight_layout()
    plt.savefig(path)
    plt.close("all")


def vs_iterations(series, path, ylabel):
    """A Fig. 3 panel: series [(label, iterations, values)], one line each in the default color cycle, in the order given
    (the paper's: Diabetes, Wine, Breast Cancer)."""
    plt.figure(figsize=(10, 6))
    for label, x, y in series:
        plt.plot(x, np.array(y, dtype=float), label=label, linewidth=5)
    plt.xlabel("Iterations", fontsize=25)
    plt.ylabel(ylabel, fontsize=25)
    plt.tick_params(axis="both", labelsize=20)
    plt.legend(fontsize=20)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close("all")


FIG4_CURVES = [("transcript", "D-DP-PM", "red", "s-"), ("rdp", "RDP", "blue", "o-"), ("basic", "Basic", "green", "^--"),
               ("1 agent", "1 agent", "darkorange", "D--"), ("2 agents", "2 agents", "purple", "v:")]


def accounting(Ts, curves, path, legend):
    """A Fig. 4 panel: curves {key: deltas} against T on linear axes (the keys of FIG4_CURVES)."""
    fig, ax = plt.subplots(figsize=(8, 7))
    for key, label, color, style in FIG4_CURVES:
        ax.plot(Ts, np.asarray(curves[key], float), style, color=color, linewidth=3.5, markersize=10, label=label)
    ax.set_yscale("linear")
    ax.set_xlabel("Iterations", fontsize=25)
    ax.set_ylabel(r"$\delta$", fontsize=25)
    ax.tick_params(axis="both", labelsize=20)
    if legend:
        ax.legend(fontsize=18)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Figs. 5-6: the embeddings and the Shepard plot
# ---------------------------------------------------------------------------------------------------------------------
CLASS_NAMES = {"wine": ["Cultivar A", "Cultivar B", "Cultivar C"],      # sklearn calls these class_0/1/2
               "breast_cancer": ["Malignant", "Benign"]}                 # sklearn's target_names, title-cased
EMBED_STYLE = {"ddppm": ("D-DP-PM", "tab:red"), "ldp_lim": ("LDP", "tab:blue"), "ldppm": ("LDP-PM", "tab:green")}


def standardize(Y):
    """Center and scale to unit Frobenius norm, as scipy.spatial.procrustes does to its first argument."""
    Yc = Y - Y.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(Yc)
    return Yc / nrm if nrm > 0 else Yc


def embedding_panel(coords, y, class_names, path, show_legend):
    """A Fig. 5 panel: one embedding (already Procrustes-aligned), colored by class; the legend on one panel only."""
    fig, ax = plt.subplots(figsize=(8, 7))
    y = np.asarray(y).ravel()
    cmap = plt.get_cmap("tab10")
    for c in sorted({int(v) for v in y}):                   # per-class scatter, so the colors are consistent
        sel = (y == c)
        ax.scatter(coords[sel, 0], coords[sel, 1], s=65, alpha=0.85, edgecolors="none", color=cmap(c % 10),
                   label=class_names[c])
    if show_legend:
        ax.legend(fontsize=20, markerscale=2, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches=None)
    plt.close(fig)


def shepard_panel(Y_true, embeddings, path, methods=("ddppm", "ldp_lim", "ldppm"), max_pairs=5000):
    """A Fig. 6 panel: every method's pairwise distances (after Procrustes alignment to the true embedding) against the
    true embedding's. Pairs are subsampled with a fixed seed when there are more than max_pairs."""
    from scipy.spatial import procrustes
    from scipy.spatial.distance import pdist
    from matplotlib.ticker import FuncFormatter
    true_std = standardize(Y_true)
    n = true_std.shape[0]
    n_pairs = n * (n - 1) // 2
    sel = slice(None)
    if n_pairs > max_pairs:
        sel = np.random.RandomState(0).choice(n_pairs, size=max_pairs, replace=False)
    d_true = pdist(true_std)[sel]
    fig, ax = plt.subplots(figsize=(8, 7))
    dmax = float(d_true.max())
    for key in methods:
        label, color = EMBED_STYLE[key]
        d_m = pdist(procrustes(Y_true, embeddings[key])[1])[sel]
        dmax = max(dmax, float(d_m.max()))
        ax.scatter(d_true, d_m, s=15, alpha=0.25, color=color, edgecolors="none", label=label)
    ax.plot([0, dmax], [0, dmax], "k--", lw=1.2)
    ax.set_xlabel("True Distance", fontsize=25)
    ax.set_ylabel("Embed Distance", fontsize=25)
    ax.tick_params(axis="both", labelsize=20)
    ax.legend(markerscale=3, fontsize=20, loc="upper left")
    ax.set_xlim(0, dmax * 1.03)
    ax.set_ylim(0, dmax * 1.03)
    hide0 = FuncFormatter(lambda v, pos: "" if abs(v) < 1e-12 else f"{v:.2f}")     # drop the 0.00
    ax.xaxis.set_major_formatter(hide0)
    ax.yaxis.set_major_formatter(hide0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches=None)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 7: the error of each direction
# ---------------------------------------------------------------------------------------------------------------------
def rank_figure(panels, path, mark_label, legend_on):
    """Fig. 7: one panel per dataset, side by side, each [(dataset, mean error per pass, median mark)]: the error of
    direction l against l, and a dashed line at the mark."""
    fig, axes = plt.subplots(1, len(panels), figsize=(8 * len(panels), 7), squeeze=False)
    for ax, (name, s_mean, mark) in zip(axes[0], panels):
        ls = np.arange(1, len(s_mean) + 1)
        ax.plot(ls, s_mean, "s-", color="red", linewidth=3.5, markersize=10, label="D-DP-PM")
        ax.axvline(mark, color="black", linestyle="--", linewidth=2.5, label=mark_label)
        ax.set_xlim(min(0.5, mark - 0.5), len(s_mean) + 0.5)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(ls)
        ax.set_xlabel("Direction $l$", fontsize=25)
        ax.set_ylabel("Error $s_l$", fontsize=25)
        ax.tick_params(axis="both", labelsize=20)
        if name in legend_on:
            ax.legend(fontsize=18, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
