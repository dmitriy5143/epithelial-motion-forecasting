"""Render Fig 1 using the release's recording-level observations and one velocity map."""

import argparse
import csv
import hashlib
import io
from math import dist
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as PlotPath
from PIL import Image
from scipy.spatial import Voronoi

EXPECTED = "62e54b432a3180a21eed4122f15dd495d5ba9a72176461d4efab00fdd9f8cd4b"
WIDTH, TOP, BOTTOM = 7.30, 5.30, -2.60
HEIGHT = TOP - BOTTOM
INK = '#172831'
NOTE = '#425B66'
TEAL = '#006F79'
AMBER = '#9D5B12'
PURPLE = "#775B98"
NEUTRAL = '#8198A2'
PAPER = '#F2F7F9'
GRID = '#CBD9DE'
SCENE_WIDTH, SCENE_HEIGHT = 2.98, 1.36
SCENE_X = 6.0
SCENE_Y = SCENE_X * SCENE_HEIGHT / SCENE_WIDTH
HISTORY = np.array([(0.63, .61), (.88, .70), (1.16, .69), (1.41, .83),
                    (1.65, .92), (1.90, 1.08), (2.18, 1.18)])
ISSUED = (3.40, 1.29)
NEAREST = (4.55, 1.84)
OBSERVED = (4.90, 1.94)
OTHERS = [(2.73, 1.27), (3.02, .87), (3.04, 1.55), (3.37, 1.73),
          (3.64, .95), (3.78, 1.52), (3.96, 2.02), (4.12, 1.12),
          (4.23, 1.66), (4.69, 1.26), (5.15, 1.52), (5.28, 1.91)]


def scores(root):
    """Calculate all displayed statistics from individual recordings, with equal weights."""
    with ZipFile(root / "publication" / "S1_Data.zip") as archive:
        def rows(table):
            raw = archive.read(f"observations/{table}.csv").decode("utf-8-sig")
            return list(csv.DictReader(io.StringIO(raw)))

        cells = rows("edge_movies")
        local = rows("island_velocity")
        tissue = [r for r in rows("historical_ensemble_recordings") if r["dataset"] == "Islands"]

    assert len(cells) == 3 and {r["recording"] for r in cells} == {"03", "10", "11"}
    assert len(local) == len(tissue) == 22
    assert len({r["recording"] for r in local}) == 22
    assert {r["recording"] for r in local} == {r["recording"] for r in tissue}

    def reduction(key):
        gains = [100 * (1 - float(r[key]) / float(r["persistence"])) for r in local]
        assert min(gains) > 0
        return mean(gains)

    estimates = {
        "issued": mean(float(r["validation_selected_selector"]) for r in cells),
        "nearest": mean(float(r["oracle64"]) for r in cells),
        "rotated": mean(float(r["random_oracle64"]) for r in cells),
        "local": reduction("scalar"),
        "spatial": reduction("spatial"),
        "field_nearest": mean(float(r["dir_oracle_rmse"]) for r in tissue),
        "field_rotated": mean(float(r["null_oracle_rmse"]) for r in tissue),
    }
    # Check that the release reproduces the reported numerical comparisons.
    assert 3.75 < estimates["issued"] / estimates["nearest"] < 4
    np.testing.assert_allclose(
        [estimates[k] for k in ("local", "spatial", "nearest", "rotated", "field_nearest", "field_rotated")],
        [8.71590694, 8.82936857, 5.47524397, 5.57282252, .05784152, .06014390], rtol=0, atol=1e-8,
    )
    return estimates


def fonts():
    """Use installed Arial when available. Alternative rendering is for inspection."""
    for family in ("Arial", "Liberation Sans", "DejaVu Sans"):
        try:
            normal, bold = [
                findfont(FontProperties(family=family, weight=weight), fallback_to_default=False)
                for weight in ("normal", "bold")
            ]
        except ValueError:
            continue
        print(f"Typeface: {family}")
        return FontProperties(fname=normal), FontProperties(fname=bold), (.86 if family == "DejaVu Sans" else 1.)
    raise RuntimeError("Install Arial or another supported typeface.")


def tissue_sketch(axis):
    """The same illustrative cell contours provide a spatial anchor in both views."""
    border = PlotPath([(0, 0), (0, 1.39), (.54, 1.61), (1.11, 1.51), (1.55, 1.44),
                       (1.78, 1.51), (2.18, 1.43), (2.48, 1.25), (2.62, .99),
                       (2.46, .74), (2.91, .50), (3.10, .19), (3.08, 0), (0, 0)],
                      [PlotPath.MOVETO, PlotPath.LINETO, *([PlotPath.CURVE3] * 10),
                       PlotPath.LINETO, PlotPath.CLOSEPOLY])
    clipping = PathPatch(border, facecolor='#E1EEF1', edgecolor='#ACCAD0', linewidth=.75, zorder=1)
    axis.add_patch(clipping)
    # One illustrative scaffold for both views. The contours carry no measurements.
    random = np.random.default_rng(16)
    centers = np.array([(.06 + .56 * column + .25 * (row % 2), .04 + .45 * row)
                        for row in range(-2, 6) for column in range(-2, 8)])
    centers += random.uniform(-.11, .11, centers.shape)
    grid = Voronoi(centers)
    for (x, y), region in zip(centers, grid.point_region, strict=True):
        cell_vertices = grid.regions[region]
        if not cell_vertices or -1 in cell_vertices:
            continue
        cell = Polygon(grid.vertices[cell_vertices], facecolor='#F2F9F9', alpha=.76,
                       edgecolor='#8AB3BA', linewidth=.62, zorder=2)
        cell.set_clip_path(clipping)
        axis.add_patch(cell)
        nucleus = Circle((x + .04, y + .025), .065, facecolor='#ABCACE', edgecolor='none', alpha=.72, zorder=3)
        nucleus.set_clip_path(clipping)
        axis.add_patch(nucleus)


def marker(axis, kind, x, y, scale=1, **options):
    style = {'candidate': ('o', NEUTRAL, NEUTRAL, 3.4),
             'issued': ('D', TEAL, 'white', 6.7),
             'nearest': ('o', 'white', AMBER, 6.7),
             'observed': ('x', INK, INK, 7.5)}[kind]
    symbol, fill, edge, size = style
    axis.plot(x, y, linestyle='none', marker=symbol, markerfacecolor=fill, markeredgecolor=edge,
              markersize=size * scale, markeredgewidth=1.27 if kind in ('observed', 'nearest') else .7,
              zorder=8, **options)


def endpoint_scene(axis, reveal):
    axis.set(xlim=(0, SCENE_X), ylim=(0, SCENE_Y), aspect='equal')
    axis.set(xticks=[], yticks=[])
    for spine in axis.spines.values():
        spine.set_color('#CADCE2')
        spine.set_linewidth(.65)
    axis.set_facecolor(PAPER)
    tissue_sketch(axis)
    axis.plot(*HISTORY.T, color=TEAL, lw=1.05, marker='o', ms=2.5, zorder=6, solid_capstyle='round')
    origin = HISTORY[-1]
    axis.add_patch(Circle(origin, .135, facecolor='white', edgecolor=TEAL, linewidth=1.1, zorder=7))
    axis.plot(*origin, marker='o', ms=2.3, color=TEAL, zorder=8)
    marker(axis, 'candidate', *np.asarray([*OTHERS, NEAREST]).T)
    marker(axis, 'issued', *ISSUED)
    if reveal:
        assert all(dist(NEAREST, OBSERVED) < dist(point, OBSERVED) for point in [*OTHERS, ISSUED])
        for position, color in [(ISSUED, TEAL), (NEAREST, AMBER)]:
            axis.plot([position[0], OBSERVED[0]], [position[1], OBSERVED[1]], color=color,
                      lw=1.05, linestyle=(0, (2.0, 1.8)), zorder=5)
        marker(axis, 'nearest', *NEAREST)
        marker(axis, 'observed', *OBSERVED)


def build(ex, data):
    normal, bold, font_scale = fonts()
    plt.rcParams.update({"pdf.fonttype": 42, "figure.facecolor": "white"})
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=180)
    canvas = fig.add_axes((0, 0, 1, 1), frameon=False)
    canvas.set(xlim=(0, WIDTH), ylim=(BOTTOM, TOP), aspect="equal")
    canvas.set_axis_off()

    def label(x, y, text, *, size=8.5, strong=False, color=INK, align="left"):
        canvas.text(x, y, text, ha=align, va="center", color=color, size=size * font_scale,
                    fontproperties=bold if strong else normal, zorder=12)

    def rule(x1, y1, x2, y2, *, color=GRID, width=.75):
        canvas.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="butt")

    def arrow(x1, y1, x2, y2, *, color=TEAL, width=.85, head=7):
        canvas.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", shrinkA=0,
                                         shrinkB=0, linewidth=width, mutation_scale=head, color=color))

    # Panel A illustrates a single trajectory. The error ratio uses three recordings.
    label(.24, 5.03, "A", size=11.5, strong=True, color=TEAL)
    label(.52, 5.03, "Forecast the displacement of one cell", size=11.5, strong=True)
    label(.24, 4.68, "Forecast issued", size=9.5, strong=True, color=TEAL)
    label(4.08, 4.68, "Endpoint measured", size=9.5, strong=True)
    label(7.06, 4.68, "Schematic", size=8, color=NOTE, align="right")
    for left, reveal in [(.24, False), (4.08, True)]:
        axes = canvas.inset_axes([left, 3.18, SCENE_WIDTH, SCENE_HEIGHT], transform=canvas.transData)
        endpoint_scene(axes, reveal)
    arrow(3.35, 3.83, 3.95, 3.83, width=1.04, head=8)
    label(3.65, 4.01, "60 min", size=8.5, color=TEAL, align="center")
    for x, name, ink, text in [(.32, "candidate", NOTE, "Candidate endpoint"),
                               (1.97, "issued", TEAL, "Issued candidate"),
                               (4.14, "nearest", AMBER, "Closest in hindsight"),
                               (5.86, "observed", INK, "Measured endpoint")]:
        marker(canvas, name, x, 2.97, scale=.83)
        label(x + .11, 2.97, text, color=ink, size=8)

    label(.24, 2.64, "The issued forecast had nearly four times the error of the closest candidate in hindsight.",
          size=9.7, strong=True)
    rule(.24, 2.41, 7.06, 2.41, width=.85)
    label(.24, 2.17, "B", size=11.5, strong=True, color=TEAL)
    label(.52, 2.17, "Forecast tissue velocity at one site over the next 10 minutes", size=11.5, strong=True)
    # B. The last observed field locates the target for both models.
    # The two glyphs represent information sources, not exact sampling stencils.
    label(7.06,2.17,"22 MDCK islands",size=8.1,color=NOTE,align="right")
    left,bottom,width,height=.24,.395,1.76,1.285
    label(left+width/2,1.865,"Latest velocity field",size=9.4,strong=True,align="center",color=TEAL)
    axis=canvas.inset_axes([left,bottom,width,height],transform=canvas.transData)
    axis.set_facecolor(PAPER)
    axis.set(xticks=[],yticks=[])
    for spine in axis.spines.values():
        spine.set_color("#C6D9DF")
        spine.set_linewidth(.65)
    mask = ex["mask"]
    center=(914.5,1011.)
    span=1750.
    axis.set(xlim=(center[0]-span*width/(2*height),center[0]+span*width/(2*height)),
             ylim=(center[1]+span/2,center[1]-span/2))
    gx = np.arange(mask.shape[1]) * 4 + 1
    gy = np.arange(mask.shape[0]) * 4 + 1
    axis.contourf(gx, gy, mask, levels=[.5, 1.5], colors=["#DBEFEF"])
    axis.contour(gx, gy, mask, levels=[.5], colors=[TEAL], linewidths=.6)
    factor = 400.
    axis.quiver(ex["x"], ex["y"], ex["u"] * factor, ex["v"] * factor,
                angles="xy", scale_units="xy", scale=1, width=.0058,
                headwidth=3, headlength=3.3, headaxislength=3, color=TEAL)
    site = ex["site"]

    def target(ax,x,y,size):
        ax.plot(x,y,"o",ms=size,mec=INK,mfc="white",mew=1.,zorder=9)
        ax.plot(x,y,"o",ms=size*.41,mec="none",mfc=INK,zorder=10)
    target(axis,*site,7.05)
    scale=.5*factor*height/span
    arrow(.28,.225,.28+scale,.225,head=5)
    label(.28+scale+.055,.225,"0.5 µm/min",size=8,color=NOTE)
    target(canvas,1.235,.225,5.75)
    label(1.325,.225,"Target site",size=8,color=NOTE)
    label(2.26,1.865,"Velocity history used",size=9.4,strong=True)
    label(2.26,1.65,"Last two 10-min intervals",size=8.05,color=NOTE)
    label(4.61,1.865,"Mean reduction in RMSE",size=9.4,strong=True)
    label(4.61,1.65,"Relative to repeating the last velocity",size=8.05,color=NOTE)
    bar_x=4.61
    bar_w=2.06
    rule(bar_x,.445,bar_x,1.41,width=.85,color=NOTE)
    for k,(yy,model,val) in enumerate([(1.2,"Target site only",data["local"]),
                                       (.655,"Target site and neighbors",data["spatial"])]):
        for di in range(-1,2):
            for dj in range(-1,2):
                px,py=2.425+.124*dj,yy+.124*di
                if di==dj==0:
                    target(canvas,px,py,5.9)
                else:
                    canvas.plot(px,py,"o",ms=3.75,mew=.65,mec=TEAL if k else "#CBD8DD",
                                mfc=TEAL if k else "white")
        label(2.68,yy,model,size=8.65)
        ww=bar_w*val/10
        canvas.add_patch(Rectangle((bar_x,yy-.079),ww,.158,ec="none",fc=TEAL))
        label(bar_x+ww+.095,yy,f"{val:.2f}%",size=9.2,strong=True,color=TEAL)
    rule(bar_x,.445,bar_x+bar_w,.445,width=.7)
    for n in (0,5,10):
        xx=bar_x+bar_w*n/10
        rule(xx,.445,xx,.39,color=NOTE,width=.7)
        label(xx,.26,f"{n}%",size=8,color=NOTE,align="center")
    label(.24,-.035,"The average error fell by nearly the same amount with and without information from neighbors.",
          strong=True,size=9.6)

    # C. Each correction rotates independently. The nearest one changes identity.
    rule(.24,-.26,7.06,-.26,width=.85)
    label(.24,-.505,"C",size=11.5,strong=True,color=TEAL)
    label(.52,-.505,"Randomize directions while keeping correction lengths fixed",size=11.5,strong=True)
    label(7.06,-.505,"4 of 64 illustrated",size=8.1,color=NOTE,align="right")
    original=np.array([[.395,.107],[-.348,.321],[-.285,-.224],[.138,-.313]])
    angle=np.deg2rad([-119,10,-16,137])
    rotated=np.linalg.norm(original,axis=1)[:,None]*np.column_stack((np.cos(angle),np.sin(angle)))
    np.testing.assert_allclose(np.linalg.norm(original,axis=1),np.linalg.norm(rotated,axis=1),atol=1e-14)
    measured=np.array([.468,.228])
    colors=[TEAL,PURPLE,"#647D90","#798E8E"]
    symbols=["o","^","v","p"]
    strokes=["solid",(0,(3,1.35)),"solid","solid"]
    for k,(left,offsets,title) in enumerate([(.24,original,"Original directions"),
                                           (1.885,rotated,"Random directions")]):
        w,h=1.495,.965
        label(left+w/2,-.81,title,size=8.5,strong=True,align="center")
        base=np.array([left+.692,-1.385])
        canvas.add_patch(Rectangle((left,-1.865),w,h,ec="#C6D9DF",fc=PAPER,lw=.65,zorder=0))
        closest=np.argmin(np.linalg.norm(offsets-measured,axis=1))
        assert closest==k
        for j,(vec,hue) in enumerate(zip(offsets,colors)):
            tip=base+vec
            canvas.plot([base[0],tip[0]],[base[1],tip[1]],color=hue,lw=1.38 if j<2 else 1.1,ls=strokes[j])
            canvas.plot(*tip,symbols[j],ms=[4.85,5.75,5.35,5.8][j],mfc=hue,mec="white",mew=.57,zorder=7)
            if j==closest:
                canvas.plot(*tip,"o",ms=8.35,mfc="none",mec=AMBER,mew=1.08,zorder=9)
                canvas.plot([tip[0],(base+measured)[0]],[tip[1],(base+measured)[1]],
                            ls=(0,(1.6,1.3)),lw=1.18,color=AMBER,zorder=4)
        canvas.plot(*base,"s",ms=4.7,mec="white",mew=.55,mfc=INK,zorder=8)
        marker(canvas,"observed",*(base+measured),scale=.87)
    label(3.62,-.81,"RMSE of the closest candidate",size=9.4,strong=True)
    label(5.54,-1.10,"Original",size=8.55,strong=True,align="center")
    label(6.57,-1.10,"Randomized",size=8.55,strong=True,align="center")
    rule(3.62,-1.23,7.06,-1.23,width=.75)
    for yy,what,before,after,unit in [
        (-1.39,"Cell displacement",f"{data['nearest']:.2f}",f"{data['rotated']:.2f}","px"),
        (-1.66,"Tissue velocity",f"{data['field_nearest']:.4f}",f"{data['field_rotated']:.4f}","µm/min"),
    ]:
        label(3.62,yy,what,size=8.55)
        label(5.54,yy,before+" "+unit,size=8.4,align="center")
        label(6.57,yy,after+" "+unit,size=8.4,align="center")
    rule(3.62,-1.86,7.06,-1.86,width=.75)
    canvas.plot(.295,-2.04,"s",ms=4.7,mec=INK,mew=.4,mfc=INK)
    label(.394,-2.04,"Baseline forecast",size=8.05,color=NOTE)
    marker(canvas,"observed",1.82,-2.04,scale=.77)
    label(1.93,-2.04,"Observation",size=8.05,color=NOTE)
    marker(canvas,"nearest",3.04,-2.04,scale=.84)
    label(3.15,-2.04,"Closest in hindsight",size=8.05,color=NOTE)
    label(.24,-2.345,"At both scales, the closest candidate’s RMSE rose only slightly after randomization.",
          size=9.6,strong=True)


    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for text in canvas.texts:
        box = text.get_window_extent(renderer)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), text.get_text()
        for other, other_box in boxes:
            assert not box.overlaps(other_box), (text.get_text(), other.get_text())
        boxes.append((text, box))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="repository root containing publication/S1_Data.zip")
    parser.add_argument("--out", type=Path, required=True, help="output directory for Fig1.tif")
    parser.add_argument("--check", action="store_true", help="require the reference TIFF SHA-256")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / "Fig1.tif"
    if target.exists():
        raise FileExistsError("Use a new output directory to avoid overwriting Fig1.tif.")
    data = scores(args.root)
    for name, value in data.items():
        print(f"{name}: {value:.10g}")
    with np.load(Path(__file__).with_name("velocity_map.npz"), allow_pickle=False) as example:
        figure = build(example, data)
    try:
        # Keep the intermediate raster in memory.
        stream = io.BytesIO()
        figure.savefig(stream, format="tiff", dpi=600)
        stream.seek(0)
        with Image.open(stream) as raw:
            rgb = raw.convert("RGB")
        with target.open("xb") as file:
            rgb.save(file, format="TIFF", dpi=(600, 600), compression="tiff_lzw")
    finally:
        plt.close(figure)
    with Image.open(target) as final:
        assert final.mode == "RGB" and final.size == (round(WIDTH * 600), round(HEIGHT * 600))
        assert final.info["dpi"] == (600.0, 600.0)
        assert final.info["compression"] == "tiff_lzw" and final.n_frames == 1
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"Fig1.tif SHA-256: {digest}")
    if digest == EXPECTED:
        print("Exact match to the reference TIFF.")
    elif args.check:
        raise SystemExit("TIFF differs from the reference. Check font and rendering-library versions.")
    else:
        print("Different rendering. Exact matching requires the reference fonts and libraries.")


if __name__ == "__main__":
    main()
