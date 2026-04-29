#!/usr/bin/env python3
"""
prosperity_lag_analyzer.py
--------------------------
Tests whether assets in Prosperity price data follow each other
with a time lag, using Cross-Correlation Function (CCF) analysis on
normalised mid-price log-returns.

Modes:
  1x N  – one leader vs all others  (--leader ASSET)
  N x N – full pairwise matrix      (--full_matrix)
  auto  – auto-detect top leaders   (--auto_leaders N)

Usage:
    # 1xN
    python prosperity_lag_analyzer.py \
        --files prices_round_5_day_2.csv \
        --leader PEBBLES_XL --max_lag 20 --top_n 9

    # NxN full matrix
    python prosperity_lag_analyzer.py \
        --files prices_round_5_day_2.csv \
        --full_matrix --max_lag 15 --out_dir output
"""

import argparse
import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False

warnings.filterwarnings("ignore")

PALETTE = {
    "sig_pos": "#2ecc71",
    "sig_neg": "#e74c3c",
    "insig":   "#95a5a6",
    "leader":  "#3498db",
    "ci":      "#f39c12",
    "bg":      "#0d0d1a",
    "bg2":     "#1a1a2e",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_prices(files: list[str]) -> pd.DataFrame:
    """Load & concatenate Prosperity price CSVs → wide mid-price DataFrame."""
    frames = []
    for f in sorted(files):
        df = pd.read_csv(f, sep=";",
                         usecols=["day", "timestamp", "product", "mid_price"])
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values(["day", "timestamp"])
    wide = raw.pivot_table(index=["day", "timestamp"], columns="product",
                           values="mid_price", aggfunc="mean")
    return wide.sort_index()


# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def compute_returns(wide: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    if method == "log":
        return np.log(wide / wide.shift(1)).dropna()
    return wide.pct_change().dropna()


def normalise(arr: np.ndarray) -> np.ndarray:
    m, s = arr.mean(), arr.std()
    return (arr - m) / s if s > 1e-12 else arr * 0


# ─────────────────────────────────────────────────────────────────────────────
# 3. CROSS-CORRELATION (single pair)
# ─────────────────────────────────────────────────────────────────────────────

def ccf_analysis(leader: pd.Series, follower: pd.Series,
                 max_lag: int = 30) -> dict:
    """
    CCF for lags -max_lag..+max_lag.
    Positive lag k: leader[t] predicts follower[t+k].
    """
    n = min(len(leader), len(follower))
    x = normalise(leader.iloc[:n].values.astype(float))
    y = normalise(follower.iloc[:n].values.astype(float))
    ci_bound = 1.96 / np.sqrt(n)

    lags = list(range(-max_lag, max_lag + 1))
    corrs, pvals = [], []
    for lag in lags:
        if lag == 0:
            c, p = stats.pearsonr(x, y)
        elif lag > 0:
            c, p = stats.pearsonr(x[:-lag], y[lag:])
        else:
            c, p = stats.pearsonr(x[-lag:], y[:lag])
        corrs.append(c)
        pvals.append(p)

    corrs = np.array(corrs)
    pvals = np.array(pvals)

    # Best positive lag (leader → follower direction, k >= 1)
    pos_mask = np.array(lags) >= 1
    pos_corrs = corrs[pos_mask]
    pos_lags  = np.array(lags)[pos_mask]
    best_idx  = np.argmax(np.abs(pos_corrs))
    best_lag  = int(pos_lags[best_idx])
    best_corr = float(pos_corrs[best_idx])
    best_pval = float(pvals[lags.index(best_lag)])

    return {
        "lags": lags, "corrs": corrs.tolist(), "pvals": pvals.tolist(),
        "ci_bound": ci_bound,
        "best_lag": best_lag, "best_corr": best_corr, "best_pval": best_pval,
        "n": n,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. 1×N ANALYSIS  (one leader → all others)
# ─────────────────────────────────────────────────────────────────────────────

def run_all_pairs(returns: pd.DataFrame, leader: str,
                  max_lag: int = 30, alpha: float = 0.05) -> pd.DataFrame:
    if leader not in returns.columns:
        raise ValueError(f"Leader '{leader}' not found. "
                         f"Available: {sorted(returns.columns.tolist())}")
    results = []
    for col in returns.columns:
        if col == leader:
            continue
        r = ccf_analysis(returns[leader], returns[col], max_lag)
        results.append({
            "follower":         col,
            "best_lag":         r["best_lag"],
            "corr_at_best_lag": round(r["best_corr"], 5),
            "p_value":          round(r["best_pval"], 6),
            "significant":      r["best_pval"] < alpha,
            "n_obs":            r["n"],
            "ci_bound":         round(r["ci_bound"], 5),
        })
    df = pd.DataFrame(results)
    return df.sort_values("corr_at_best_lag", ascending=False, key=np.abs)


# ─────────────────────────────────────────────────────────────────────────────
# 5. N×N ANALYSIS  (all pairs, both directions)
# ─────────────────────────────────────────────────────────────────────────────

def run_full_matrix(returns: pd.DataFrame, max_lag: int = 20,
                    alpha: float = 0.05) -> pd.DataFrame:
    """
    Run CCF for every ordered pair (A, B) with A != B.
    Returns a long-format DataFrame with one row per directed pair.
    """
    assets = returns.columns.tolist()
    n_assets = len(assets)
    total = n_assets * (n_assets - 1)
    print(f"[i] Full matrix: {n_assets} assets → {total} directed pairs")

    records = []
    for i, leader in enumerate(assets):
        for j, follower in enumerate(assets):
            if leader == follower:
                continue
            r = ccf_analysis(returns[leader], returns[follower], max_lag)
            records.append({
                "leader":   leader,
                "follower": follower,
                "best_lag": r["best_lag"],
                "corr":     round(r["best_corr"], 5),
                "p_value":  round(r["best_pval"], 6),
                "significant": r["best_pval"] < alpha,
                "ci_bound": round(r["ci_bound"], 5),
            })
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_assets}] done...")

    return pd.DataFrame(records)


def net_direction(matrix_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per unordered pair {A, B}: compare corr(A→B) vs corr(B→A).
    net_leader = asset with higher |corr| in leading direction.
    bidirectional = True if both directions are significant.
    """
    sig = matrix_df[matrix_df["significant"]].copy()
    records = []
    checked = set()

    for _, row in sig.iterrows():
        a, b = row["leader"], row["follower"]
        if (b, a) in checked or (a, b) in checked:
            continue
        checked.add((a, b))

        corr_ab = row["corr"]
        rev = sig[(sig["leader"] == b) & (sig["follower"] == a)]
        corr_ba = float(rev["corr"].values[0]) if len(rev) > 0 else 0.0
        lag_ab  = row["best_lag"]
        lag_ba  = int(rev["best_lag"].values[0]) if len(rev) > 0 else None

        net = a if abs(corr_ab) >= abs(corr_ba) else b
        records.append({
            "asset_A":          a,
            "asset_B":          b,
            "corr_A_leads_B":   corr_ab,
            "lag_A_leads_B":    lag_ab,
            "corr_B_leads_A":   corr_ba,
            "lag_B_leads_A":    lag_ba,
            "net_leader":       net,
            "lead_strength":    round(abs(corr_ab) - abs(corr_ba), 5),
            "bidirectional":    abs(corr_ab) > 0 and abs(corr_ba) > 0,
        })

    df = pd.DataFrame(records)
    return df.sort_values("lead_strength", ascending=False, key=np.abs)


# ─────────────────────────────────────────────────────────────────────────────
# 6. VISUALISATION – 1×N
# ─────────────────────────────────────────────────────────────────────────────

def plot_ccf_single(leader: str, follower: str,
                    ccf_data: dict, ax: plt.Axes) -> None:
    lags  = np.array(ccf_data["lags"])
    corrs = np.array(ccf_data["corrs"])
    ci    = ccf_data["ci_bound"]
    colors = [
        PALETTE["insig"] if abs(c) < ci
        else (PALETTE["sig_pos"] if c > 0 else PALETTE["sig_neg"])
        for c in corrs
    ]
    ax.bar(lags, corrs, color=colors, width=0.8, zorder=3)
    ax.axhline( ci, color=PALETTE["ci"], ls="--", lw=1.2, label=f"±95% CI ({ci:.4f})")
    ax.axhline(-ci, color=PALETTE["ci"], ls="--", lw=1.2)
    ax.axhline(0,   color="white", lw=0.4)
    ax.axvline(0,   color="white", lw=0.4, ls=":")
    bl, bc = ccf_data["best_lag"], ccf_data["best_corr"]
    ax.axvline(bl, color=PALETTE["leader"], lw=1.5, ls="-.", alpha=0.8)
    ax.annotate(f"lag={bl}\nr={bc:.3f}",
                xy=(bl, bc), xytext=(bl + 1.5, bc + 0.01),
                fontsize=7, color=PALETTE["leader"])
    ax.set_title(f"{leader}  →  {follower}", fontsize=9, fontweight="bold", pad=4)
    ax.set_xlabel("Lag (timesteps)", fontsize=7)
    ax.set_ylabel("Pearson r", fontsize=7)
    ax.legend(fontsize=6, loc="upper left")
    ax.tick_params(labelsize=6)
    ax.set_facecolor(PALETTE["bg2"])
    ax.grid(axis="y", color="#444", linewidth=0.5)


def plot_ccf_overview(leader: str, returns: pd.DataFrame,
                      summary: pd.DataFrame, max_lag: int,
                      top_n: int, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    top_followers = summary.head(top_n)["follower"].tolist()

    # CCF grid
    ncols = 3
    nrows = int(np.ceil(top_n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6 * ncols, 4 * nrows),
                             facecolor=PALETTE["bg"])
    for i, follower in enumerate(top_followers):
        plot_ccf_single(leader, follower,
                        ccf_analysis(returns[leader], returns[follower], max_lag),
                        axes.flatten()[i])
    for j in range(len(top_followers), nrows * ncols):
        axes.flatten()[j].set_visible(False)
    fig.suptitle(
        f"CCF Analysis  |  Leader: {leader}  |  Top-{top_n} Followers",
        fontsize=13, fontweight="bold", color="white", y=1.01)
    plt.tight_layout(pad=2.0)
    path = os.path.join(out_dir, f"ccf_grid_{leader}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] CCF grid       → {path}")

    # Heatmap
    heat = {f: ccf_analysis(returns[leader], returns[f], max_lag)["corrs"]
            for f in top_followers}
    lag_labels = list(range(-max_lag, max_lag + 1))
    heat_df = pd.DataFrame(heat, index=lag_labels).T
    fig2, ax = plt.subplots(
        figsize=(max(16, max_lag), max(6, top_n * 0.55)),
        facecolor=PALETTE["bg"])
    im = ax.imshow(heat_df.values, aspect="auto", cmap="RdYlGn",
                   vmin=-0.1, vmax=0.1)
    ax.set_xticks(range(len(lag_labels)))
    ax.set_xticklabels(lag_labels, fontsize=6, rotation=90)
    ax.set_yticks(range(len(top_followers)))
    ax.set_yticklabels(top_followers, fontsize=7)
    ax.set_xlabel("Lag", fontsize=9, color="white")
    ax.set_title(f"CCF Heatmap  |  Leader: {leader}",
                 fontsize=12, fontweight="bold", color="white", pad=8)
    ax.tick_params(colors="white")
    cbar = plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
    cbar.set_label("Pearson r", color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    fig2.patch.set_facecolor(PALETTE["bg"])
    plt.tight_layout()
    path2 = os.path.join(out_dir, f"heatmap_{leader}.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] Heatmap        → {path2}")

    # Summary bar
    sig = summary[summary["significant"]].head(20)
    colors = [PALETTE["sig_pos"] if c > 0 else PALETTE["sig_neg"]
              for c in sig["corr_at_best_lag"]]
    fig3, ax = plt.subplots(figsize=(14, max(5, len(sig) * 0.45)),
                             facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg2"])
    bars = ax.barh(sig["follower"], sig["corr_at_best_lag"],
                   color=colors, edgecolor="none")
    for bar, lag in zip(bars, sig["best_lag"]):
        ax.text(bar.get_width() + 0.001,
                bar.get_y() + bar.get_height() / 2,
                f"lag={lag}", va="center", ha="left",
                fontsize=7, color="white")
    ax.axvline(0, color="white", lw=0.5)
    ax.set_xlabel("Correlation at best lag", color="white")
    ax.set_title(f"Significant Followers of  {leader}  (p < 0.05)",
                 fontsize=12, fontweight="bold", color="white", pad=8)
    ax.tick_params(colors="white", labelsize=8)
    plt.tight_layout()
    path3 = os.path.join(out_dir, f"summary_bar_{leader}.png")
    plt.savefig(path3, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] Summary bar    → {path3}")


def plot_price_overlay(leader: str, follower: str,
                       wide: pd.DataFrame, best_lag: int,
                       out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    if leader not in wide.columns or follower not in wide.columns:
        return
    l = wide[leader].reset_index(drop=True).dropna()
    f = wide[follower].reset_index(drop=True).dropna()
    n = min(len(l), len(f))

    def norm01(s):
        return (s - s.min()) / (s.max() - s.min() + 1e-12)

    fig, ax = plt.subplots(figsize=(16, 4), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg2"])
    ax.plot(norm01(l.iloc[:n].values), color=PALETTE["leader"],
            lw=0.8, alpha=0.9, label=f"{leader} (leader)")
    ax.plot(norm01(f.iloc[:n].values), color=PALETTE["sig_pos"],
            lw=0.8, alpha=0.9, label=f"{follower} (follower)")
    shifted = norm01(l.shift(-best_lag).iloc[:n].dropna().values)
    ax.plot(np.arange(best_lag, best_lag + len(shifted)), shifted,
            color=PALETTE["ci"], lw=0.8, alpha=0.7, ls="--",
            label=f"{leader} shifted lag={best_lag}")
    ax.set_title(f"Price Overlay: {leader} → {follower}  (lag={best_lag})",
                 fontsize=11, fontweight="bold", color="white")
    ax.legend(fontsize=8, facecolor=PALETTE["bg2"], labelcolor="white")
    ax.tick_params(colors="white", labelsize=7)
    ax.set_xlabel("Timestep", color="white")
    ax.set_ylabel("Normalised mid-price", color="white")
    plt.tight_layout()
    path = os.path.join(out_dir, f"overlay_{leader}__{follower}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] Overlay        → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. VISUALISATION – N×N
# ─────────────────────────────────────────────────────────────────────────────

def plot_matrix_heatmap(matrix_df: pd.DataFrame, out_dir: str) -> None:
    """Pivot N×N corr table → heatmap of best-lag correlations."""
    os.makedirs(out_dir, exist_ok=True)
    pivot = matrix_df.pivot(index="leader", columns="follower", values="corr")
    pivot = pivot.fillna(0)
    n = len(pivot)
    fig, ax = plt.subplots(figsize=(max(14, n * 0.35), max(12, n * 0.3)),
                            facecolor=PALETTE["bg"])
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                   vmin=-0.15, vmax=0.15)
    ax.set_xticks(range(n))
    ax.set_xticklabels(pivot.columns, fontsize=5, rotation=90)
    ax.set_yticks(range(n))
    ax.set_yticklabels(pivot.index, fontsize=5)
    ax.set_title("N×N Lead-Lag Correlation Matrix  (best positive lag)",
                 fontsize=12, fontweight="bold", color="white", pad=8)
    ax.tick_params(colors="white")
    cbar = plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
    cbar.set_label("Pearson r at best lag", color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    fig.patch.set_facecolor(PALETTE["bg"])
    plt.tight_layout()
    path = os.path.join(out_dir, "matrix_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] Matrix heatmap → {path}")


def plot_lag_heatmap(matrix_df: pd.DataFrame, out_dir: str) -> None:
    """Heatmap of best-lag values (not correlations)."""
    os.makedirs(out_dir, exist_ok=True)
    pivot = matrix_df.pivot(index="leader", columns="follower",
                             values="best_lag").fillna(0)
    n = len(pivot)
    fig, ax = plt.subplots(figsize=(max(14, n * 0.35), max(12, n * 0.3)),
                            facecolor=PALETTE["bg"])
    im = ax.imshow(pivot.values, cmap="plasma", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_xticklabels(pivot.columns, fontsize=5, rotation=90)
    ax.set_yticks(range(n))
    ax.set_yticklabels(pivot.index, fontsize=5)
    ax.set_title("N×N Best-Lag Matrix  (timesteps leader leads follower)",
                 fontsize=12, fontweight="bold", color="white", pad=8)
    ax.tick_params(colors="white")
    cbar = plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
    cbar.set_label("Best lag (timesteps)", color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    fig.patch.set_facecolor(PALETTE["bg"])
    plt.tight_layout()
    path = os.path.join(out_dir, "lag_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] Lag heatmap    → {path}")


def plot_net_direction_bar(net_df: pd.DataFrame, out_dir: str,
                            top_n: int = 30) -> None:
    """Bar chart of top pairs by lead strength."""
    os.makedirs(out_dir, exist_ok=True)
    top = net_df.head(top_n).copy()
    top["pair"] = top["asset_A"] + "  →  " + top["asset_B"]
    top["pair"] = top.apply(
        lambda r: f"{r['net_leader']}  →  "
                  f"{r['asset_B'] if r['net_leader']==r['asset_A'] else r['asset_A']}",
        axis=1)
    fig, ax = plt.subplots(figsize=(14, max(6, top_n * 0.4)),
                            facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg2"])
    bars = ax.barh(top["pair"], top["lead_strength"].abs(),
                   color=PALETTE["sig_pos"], edgecolor="none")
    ax.set_xlabel("|corr(A→B)| − |corr(B→A)|  (lead strength)", color="white")
    ax.set_title("Top Directional Lead-Lag Pairs  (significant only)",
                 fontsize=12, fontweight="bold", color="white", pad=8)
    ax.tick_params(colors="white", labelsize=7)
    ax.axvline(0, color="white", lw=0.5)
    plt.tight_layout()
    path = os.path.join(out_dir, "net_direction_bar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] Net direction  → {path}")


def plot_lead_lag_graph(net_df: pd.DataFrame, out_dir: str,
                         min_strength: float = 0.005) -> None:
    """Directed graph: nodes = assets, edges = net lead direction."""
    if not HAS_NX:
        print("[!] networkx not installed — skipping graph. pip install networkx")
        return
    os.makedirs(out_dir, exist_ok=True)
    G = nx.DiGraph()
    for _, row in net_df.iterrows():
        if abs(row["lead_strength"]) < min_strength:
            continue
        leader   = row["net_leader"]
        follower = row["asset_B"] if leader == row["asset_A"] else row["asset_A"]
        G.add_edge(leader, follower,
                   weight=abs(row["lead_strength"]),
                   lag=row["lag_A_leads_B"] if leader == row["asset_A"]
                       else row["lag_B_leads_A"])

    if len(G.nodes) == 0:
        print("[!] Graph is empty — lower --min_strength or check significance threshold")
        return

    # Node colour by out-degree (more edges out = stronger leader)
    out_deg = dict(G.out_degree())
    max_deg = max(out_deg.values()) if out_deg else 1
    node_colors = [plt.cm.YlOrRd(out_deg.get(n, 0) / max_deg) for n in G.nodes]
    edge_weights = [G[u][v]["weight"] * 30 for u, v in G.edges]

    fig, ax = plt.subplots(figsize=(18, 14), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    pos = nx.spring_layout(G, seed=42, k=2.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=600,
                           node_color=node_colors, alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=5.5,
                             font_color="white", font_weight="bold")
    nx.draw_networkx_edges(G, pos, ax=ax,
                           width=edge_weights,
                           edge_color=PALETTE["sig_pos"],
                           arrows=True, arrowsize=15,
                           connectionstyle="arc3,rad=0.1",
                           alpha=0.7)
    ax.set_title("Lead-Lag Directed Graph  (edge = net leader → follower)",
                 fontsize=13, fontweight="bold", color="white", pad=10)
    ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap="YlOrRd",
                                norm=plt.Normalize(0, max_deg))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label("Out-degree (# assets led)", color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    plt.tight_layout()
    path = os.path.join(out_dir, "lead_lag_graph.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] Lead-lag graph → {path}")


def plot_leader_ranking(matrix_df: pd.DataFrame, out_dir: str) -> None:
    """Rank assets by total significant outgoing lead count."""
    os.makedirs(out_dir, exist_ok=True)
    sig = matrix_df[matrix_df["significant"]]
    rank = (sig.groupby("leader")["follower"].count()
              .sort_values(ascending=False)
              .reset_index()
              .rename(columns={"follower": "n_significant_followers"}))
    fig, ax = plt.subplots(figsize=(14, max(5, len(rank) * 0.35)),
                            facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg2"])
    ax.barh(rank["leader"], rank["n_significant_followers"],
            color=PALETTE["leader"], edgecolor="none")
    ax.set_xlabel("# Significant Followers (p < 0.05)", color="white")
    ax.set_title("Leader Ranking — Which Asset Leads the Most?",
                 fontsize=12, fontweight="bold", color="white", pad=8)
    ax.tick_params(colors="white", labelsize=7)
    plt.tight_layout()
    path = os.path.join(out_dir, "leader_ranking.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"[✓] Leader ranking → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def auto_detect_leaders(returns: pd.DataFrame, n: int) -> list[str]:
    leaders = returns.var().sort_values(ascending=False).head(n).index.tolist()
    print(f"[i] Auto-leaders (top-{n} variance): {leaders}")
    return leaders


# ─────────────────────────────────────────────────────────────────────────────
# 9. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Detect lagged lead-follow relationships in Prosperity price data.")
    p.add_argument("--files", nargs="+",
                   default=sorted(glob.glob("prices_round_*.csv")))
    p.add_argument("--leader",       type=str,   default=None)
    p.add_argument("--max_lag",      type=int,   default=20)
    p.add_argument("--top_n",        type=int,   default=9)
    p.add_argument("--out_dir",      type=str,   default="output/lag_analysis")
    p.add_argument("--overlay",      type=str,   default=None)
    p.add_argument("--alpha",        type=float, default=0.05)
    p.add_argument("--auto_leaders", type=int,   default=0)
    p.add_argument("--full_matrix",  action="store_true",
                   help="Run full N×N pairwise analysis")
    p.add_argument("--min_strength", type=float, default=0.005,
                   help="Min lead_strength for graph edges (default: 0.005)")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.files:
        print("[!] No price CSV files found.")
        return

    print(f"[i] Loading {len(args.files)} file(s)...")
    wide    = load_prices(args.files)
    returns = compute_returns(wide, method="log")
    print(f"[i] Matrix: {returns.shape[0]} timesteps × {returns.shape[1]} assets")
    os.makedirs(args.out_dir, exist_ok=True)

    # ── Mode: N×N full matrix ─────────────────────────────────────────────────
    if args.full_matrix:
        print("\n[→] Mode: Full N×N matrix")
        matrix_df = run_full_matrix(returns, args.max_lag, args.alpha)

        csv_path = os.path.join(args.out_dir, "full_matrix.csv")
        matrix_df.to_csv(csv_path, index=False)
        print(f"[✓] Full matrix CSV → {csv_path}")

        net_df = net_direction(matrix_df)
        net_path = os.path.join(args.out_dir, "net_direction.csv")
        net_df.to_csv(net_path, index=False)
        print(f"[✓] Net direction CSV → {net_path}")

        print("\nTop 15 directional pairs:")
        print(net_df.head(15).to_string(index=False))

        plot_matrix_heatmap(matrix_df, args.out_dir)
        plot_lag_heatmap(matrix_df, args.out_dir)
        plot_net_direction_bar(net_df, args.out_dir, top_n=30)
        plot_leader_ranking(matrix_df, args.out_dir)
        plot_lead_lag_graph(net_df, args.out_dir, args.min_strength)

        # Overlay for best net pair
        if len(net_df) > 0:
            best_row  = net_df.iloc[0]
            net_lead  = best_row["net_leader"]
            net_foll  = (best_row["asset_B"] if net_lead == best_row["asset_A"]
                         else best_row["asset_A"])
            best_lag  = int(best_row["lag_A_leads_B"]
                            if net_lead == best_row["asset_A"]
                            else best_row["lag_B_leads_A"] or 1)
            plot_price_overlay(net_lead, net_foll, wide, best_lag, args.out_dir)

    # ── Mode: 1×N (leader specified or auto-detected) ─────────────────────────
    else:
        leaders = []
        if args.auto_leaders > 0:
            leaders = auto_detect_leaders(returns, args.auto_leaders)
        elif args.leader:
            leaders = [args.leader]
        else:
            leaders = auto_detect_leaders(returns, 1)

        all_summaries = []
        for leader in leaders:
            print(f"\n[→] Leader: {leader}")
            summary = run_all_pairs(returns, leader, args.max_lag, args.alpha)
            csv_path = os.path.join(args.out_dir, f"summary_{leader}.csv")
            summary.to_csv(csv_path, index=False)
            print(f"[✓] Summary CSV → {csv_path}")
            print(summary[summary["significant"]].head(15).to_string(index=False))

            plot_ccf_overview(leader, returns, summary,
                              args.max_lag, args.top_n, args.out_dir)

            follower = (args.overlay or
                        (summary.iloc[0]["follower"] if len(summary) > 0 else None))
            if follower:
                lag = int(summary[summary["follower"] == follower]["best_lag"].values[0])                       if follower in summary["follower"].values                       else int(summary.iloc[0]["best_lag"])
                plot_price_overlay(leader, follower, wide, lag, args.out_dir)

            summary["leader"] = leader
            all_summaries.append(summary)

        if len(all_summaries) > 1:
            full = pd.concat(all_summaries, ignore_index=True)
            full.to_csv(os.path.join(args.out_dir, "full_lag_report.csv"), index=False)

    print("\n[✓] Done.")


if __name__ == "__main__":
    main()
