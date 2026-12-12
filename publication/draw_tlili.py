"""Draw the paired Tlili predictions directly from the released numerical tables."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from PIL import Image

NAMES = {
    "hour": "Previous hour", "half_hour": "½ previous hour",
    "point_mlp": "Continuous MLP", "selected": "Selected candidate",
    "last": "6 × last 10 min", "ridge": "Ridge regression",
    "mean64": "Mean of 64", "proposal": "Base proposal", "zero": "Zero displacement",
}
MODELS = {"hour": "#0d6775", "half_hour": "#a18328", "point_mlp": "#885781"}
SOURCES = {"phase": ("Phase landmark", "o", "#167a87"),
           "nuclear": ("Nuclear marker", "D", "#c15d2f")}
W, H, DPI = 7.20, 4.18, 600
MEMBER = "results_calibrated/scores.csv"


def values(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            csv = z.read(MEMBER)
    else:
        csv = path.read_bytes()
    source = pd.read_csv(BytesIO(csv))
    sample = source[(source.scope == "coverage_sample") & (source.variant == "primary")]
    group = sample[sample["sample"] == "primary"]
    keys = pd.MultiIndex.from_product([list(NAMES), list(SOURCES)], names=["model", "observer"])
    pairs = group.set_index(["model", "observer"], verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(pairs.index, keys.sort_values())
    assert pairs.origins.eq(868).all()
    for channel in SOURCES:
        subset = pairs.xs(channel, level="observer")
        np.testing.assert_array_equal(subset.rmse.rank(), subset["rank"])
    order = pairs.xs("phase", level="observer").sort_values("rmse").index.tolist()
    blocks = sample[sample["sample"].str.startswith("block_") & sample.model.isin(MODELS)]
    series = blocks.set_index(["model", "observer", "sample"], verify_integrity=True).sort_index()
    expected = pd.MultiIndex.from_product(
        [list(MODELS), list(SOURCES), [f"block_{i}" for i in range(1, 6)]],
        names=["model", "observer", "sample"])
    pd.testing.assert_index_equal(series.index, expected.sort_values())
    assert pairs.rmse.between(2.8, 7.8).all() and series.rmse.between(2.7, 5.6).all()
    for _, q in series.groupby(level=["observer", "sample"]):
        assert q.rmse.idxmin()[0] == "hour"
    return pairs, order, series, sha256(csv).hexdigest()


def draw(scores, output, preview=None, report=None, font="Arial"):
    """Read results_calibrated/scores.csv or tlili/reference/tables.zip."""
    scores, output = Path(scores), Path(output)
    pairs, order, series, digest = values(scores)
    for weight in ("normal", "bold"):
        font_manager.findfont(font_manager.FontProperties(family=font, weight=weight),
                              fallback_to_default=False)
    ink = "#192d36"
    mpl.rcParams.update({
        "font.family": font, "font.size": 8.6, "text.color": ink, "axes.labelcolor": ink,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "axes.edgecolor": "#435865", "axes.labelsize": 8.7, "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4, "xtick.color": ink, "ytick.color": ink,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "legend.fontsize": 8.1, "axes.axisbelow": True,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.bbox": None,
    })
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    def axes(left, right):
        return fig.add_axes((left/W, 1.03/H, (right-left)/W, (H-1.42)/H))
    ax, bx = axes(1.235, 3.910), axes(4.600, 7.055)
    # The panels use the same positions, axis ranges and symbols as the released plot.
    for y, model in enumerate(order):
        q = pairs.loc[model]
        loc = np.array([q.loc[k, "rmse"] for k in SOURCES])
        ax.plot(loc, [y-.12, y+.12], color="#8c8c8c", lw=.85)
        for j, (name, marker, color) in enumerate(SOURCES.values()):
            point = ax.scatter(loc[j], y+(-.12 if j == 0 else .12),
                               color=color, s=(24, 16)[j], marker=marker, linewidths=.45,
                               edgecolors="white", zorder=3, label=name if y == 0 else None)
            assert point.get_offsets()[0, 0] == loc[j]
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.set_xticks(range(3,8))
    ax.set_xlim(2.8,7.8)
    ax.set_ylim(8.532, -.532)
    ax.set_xlabel("60-minute endpoint RMSE (movie pixels)", labelpad=5)
    for model, color in MODELS.items():
        for channel, (_, marker, _) in SOURCES.items():
            vals = series.loc[(model, channel), "rmse"].to_numpy()
            line, = bx.plot(range(1,6), vals, "-" if channel == "phase" else "--",
                            marker=marker, color=color, lw=1.04, ms=3.65 if channel=="phase" else 3.0,
                            markeredgewidth=.45, label=NAMES[model] if channel == "phase" else None)
            np.testing.assert_array_equal(line.get_ydata(), vals)
    bx.set_xlabel("Successive time block within the same movie\nSolid: phase   ·   Dashed: nuclear", labelpad=5)
    bx.set_ylabel("Endpoint RMSE (movie pixels)")
    bx.set_xticks(range(1,6))
    bx.set_yticks(np.arange(3,5.51,.5))
    bx.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    bx.set_xlim(.8,5.2)
    bx.set_ylim(2.7,5.6)
    for axis, title in ((ax, "A   Same 868 origins"), (bx, "B   Stability over time")):
        axis.set_title(title, fontsize=10.4, loc="left", fontweight="bold", pad=8)
        axis.grid(axis="x" if axis is ax else "y", lw=.55, color="#dce4e7")
    ax.legend(loc="center", bbox_to_anchor=(2.54/W,.296/H),
              bbox_transform=fig.transFigure, ncol=2, handlelength=1, columnspacing=1.3,
              handletextpad=.45, borderaxespad=0, borderpad=0)
    bx.legend(loc="center", bbox_to_anchor=(5.785/W,.296/H),
              bbox_transform=fig.transFigure, ncol=2, handlelength=1.52, columnspacing=1.08,
              handletextpad=.45, borderaxespad=0, borderpad=0, labelspacing=.56)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    sizes = []
    for obj in fig.findobj(match=Text):
        if not obj.get_visible() or not obj.get_text().strip():
            continue
        assert 8 <= obj.get_fontsize() <= 12, obj.get_text()
        sizes.append(obj.get_fontsize())
        box = obj.get_window_extent(renderer)
        assert fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1), obj.get_text()
        for other, rect in boxes:
            assert not box.overlaps(rect), (obj.get_text(),other)
        boxes.append((obj.get_text(),box))
    # Export at the native canvas resolution. Drop the opaque alpha channel for RGB TIFF.
    plate = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    plate.save(output, compression="tiff_lzw", dpi=(DPI,DPI))
    with Image.open(output) as final:
        assert final.size==(round(W*DPI),round(H*DPI)) and final.mode=="RGB"
        assert final.info["compression"]=="tiff_lzw" and final.info["dpi"]==(DPI,DPI)
        assert final.n_frames==1 and output.stat().st_size < 10_000_000
    if preview:
        fig.savefig(preview, format="png", dpi=180)
    plt.close(fig)
    audit = dict(source_table=MEMBER, source_sha256=digest, font=font, type_size_pt=[min(sizes),max(sizes)],
                 points=len(pairs), block_values=len(series), origins=868,
                 ranks_by_method={m:{v: int(pairs.loc[(m,v),"rank"]) for v in SOURCES} for m in order},
                 all_text_boxes_separate=True, size_px=plate.size, dpi=DPI,
                 tiff_sha256=sha256(output.read_bytes()).hexdigest())
    if report:
        Path(report).write_text(json.dumps(audit,indent=2)+"\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--preview",type=Path)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--font",default="Arial",help="Required font family. Default: Arial")
    args=parser.parse_args()
    print(json.dumps(draw(args.scores,args.output,args.preview,args.report,args.font)))
