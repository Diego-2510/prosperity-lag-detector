from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


def plot_pair_summary(
    pair_results: pd.DataFrame,
    out_dir: Path,
    top_n: int = 20,
) -> Path | None:
    if pair_results.empty:
        return None

    visible = pair_results.head(top_n).copy()

    visible["pair"] = visible["leader"] + " -> " + visible["follower"]

    y = np.arange(len(visible))

    fig, ax = plt.subplots(
        figsize=(
            12,
            max(
                5,
                len(visible) * 0.45,
            ),
        )
    )

    ax.barh(
        y - 0.18,
        visible["discovery_corr"],
        height=0.34,
        label="discovery",
    )

    holdout = visible["holdout_corr"].fillna(0.0)

    ax.barh(
        y + 0.18,
        holdout,
        height=0.34,
        label=("holdout at selected lag"),
    )

    ax.set_yticks(y)

    ax.set_yticklabels(visible["pair"])

    ax.invert_yaxis()

    ax.axvline(
        0.0,
        linewidth=0.8,
    )

    ax.set_xlabel("Pearson correlation")

    ax.set_title("Discovery vs holdout correlation at discovery-selected lag")

    ax.legend()

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    fig.tight_layout()

    path = out_dir / "pair_summary.png"

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    return path


def plot_confirmed_graph(
    confirmed: pd.DataFrame,
    out_dir: Path,
) -> Path | None:
    if confirmed.empty:
        return None

    graph = nx.DiGraph()

    for row in confirmed.itertuples(index=False):
        graph.add_edge(
            row.leader,
            row.follower,
            lag=int(row.selected_lag),
            corr=float(row.holdout_corr),
        )

    if graph.number_of_edges() == 0:
        return None

    fig, ax = plt.subplots(
        figsize=(
            12,
            9,
        )
    )

    positions = nx.spring_layout(
        graph,
        seed=42,
    )

    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=ax,
        node_size=1000,
    )

    nx.draw_networkx_labels(
        graph,
        positions,
        ax=ax,
        font_size=8,
    )

    nx.draw_networkx_edges(
        graph,
        positions,
        ax=ax,
        arrows=True,
        arrowsize=18,
        connectionstyle=("arc3,rad=0.08"),
    )

    edge_labels = {
        (
            u,
            v,
        ): (f"lag={data['lag']}\nr={data['corr']:.3f}")
        for (
            u,
            v,
            data,
        ) in graph.edges(data=True)
    }

    nx.draw_networkx_edge_labels(
        graph,
        positions,
        edge_labels=edge_labels,
        ax=ax,
        font_size=7,
    )

    ax.set_title("Out-of-sample confirmed lead-lag relationships")

    ax.axis("off")

    fig.tight_layout()

    path = out_dir / "confirmed_graph.png"

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    return path


def write_plots(
    pair_results: pd.DataFrame,
    confirmed: pd.DataFrame,
    out_dir: Path,
    top_n: int,
) -> list[Path]:
    written: list[Path] = []

    pair_path = plot_pair_summary(
        pair_results,
        out_dir,
        top_n=top_n,
    )

    if pair_path is not None:
        written.append(pair_path)

    graph_path = plot_confirmed_graph(
        confirmed,
        out_dir,
    )

    if graph_path is not None:
        written.append(graph_path)

    return written
