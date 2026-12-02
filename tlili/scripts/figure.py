"""Produce the publication figure from the recalculated registered-scale scores."""

import argparse
import io
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


def draw(scores, output):
    colors = ["#167a87", "#c15d2f"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "svg.fonttype": "none",
        }
    )
    s = pd.read_csv(scores)
    panel = s.query(
        "scope=='coverage_sample' and variant=='primary' and sample=='primary'"
    )
    names = {
        "hour": "Previous hour",
        "half_hour": "½ previous hour",
        "point_mlp": "Continuous MLP",
        "selected": "Selected candidate",
        "last": "6 × last 10 min",
        "ridge": "Ridge regression",
        "mean64": "Mean of 64",
        "proposal": "Base proposal",
        "zero": "Zero displacement",
    }
    order = panel.query("observer=='phase'").sort_values("rmse").model
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(10, 4.7),
        gridspec_kw={"width_ratios": [1.25, 1]},
        layout="constrained",
    )
    for y, model in enumerate(order):
        q = panel[panel.model == model].set_index("observer")
        ax.plot(
            [q.loc["phase", "rmse"], q.loc["nuclear", "rmse"]],
            [y - 0.12, y + 0.12],
            color="#8c8c8c",
            lw=1,
        )
        ax.scatter(
            q.loc["phase", "rmse"],
            y - 0.12,
            color=colors[0],
            s=42,
            zorder=3,
            label="Phase landmark" if y == 0 else None,
        )
        ax.scatter(
            q.loc["nuclear", "rmse"],
            y + 0.12,
            color=colors[1],
            marker="D",
            s=27,
            zorder=3,
            label="Nuclear marker" if y == 0 else None,
        )
    ax.set_yticks(range(len(order)), [names[v] for v in order])
    ax.invert_yaxis()
    ax.set_xlabel("60-minute endpoint RMSE (movie pixels)")
    ax.set_xlim(2.8, 7.8)
    ax.set_title(
        f"A   Same {int(panel.origins.iloc[0])} origins", loc="left", fontweight="bold"
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False)
    for model, color in [
        ("hour", "#0d6775"),
        ("half_hour", "#a18328"),
        ("point_mlp", "#885781"),
    ]:
        sub = s[
            (s.scope == "coverage_sample")
            & (s.variant == "primary")
            & s["sample"].str.startswith("block_")
            & (s.model == model)
        ]
        for channel, marker, style in [("phase", "o", "-"), ("nuclear", "D", "--")]:
            r = sub[sub.observer == channel].sort_values("sample")
            bx.plot(
                range(1, 6),
                r.rmse,
                style,
                marker=marker,
                color=color,
                ms=4,
                lw=1.4,
                label=names[model] if channel == "phase" else None,
            )
    bx.set_xlabel(
        "Successive time block within the same movie\nSolid: phase   ·   Dashed: nuclear"
    )
    bx.set_ylabel("Endpoint RMSE (movie pixels)")
    bx.set_xticks(range(1, 6))
    bx.set_ylim(2.7, 5.6)
    bx.set_title("B   Stability over time", loc="left", fontweight="bold")
    bx.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.35),
        ncol=2,
        fontsize=8,
    )
    for a in (ax, bx):
        a.grid(axis="x" if a is ax else "y", alpha=0.17)
    image = io.BytesIO()
    fig.savefig(image, format="png", dpi=450, bbox_inches="tight")
    plt.close(fig)
    image.seek(0)
    with Image.open(image) as rendered:
        plate = rendered.convert("RGB")
        plate.thumbnail((3240, 100000), Image.Resampling.LANCZOS)
        plate.save(output, compression="tiff_lzw", dpi=(450, 450))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.scores, args.output)
