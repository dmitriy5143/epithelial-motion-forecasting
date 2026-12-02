"""Causal dark-interior landmarks from Tlili S1. Independent of fluorescence."""
import csv
import gzip

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

def centers(img):
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.65)
    dark = cv2.GaussianBlur(sm, (0, 0), 2.0) - sm
    tissue = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 5) > 24
    connected, n_labels = ndimage.label(tissue)
    if not n_labels:
        raise ValueError("No extended tissue region")
    counts = np.bincount(connected.ravel())
    counts[0] = 0
    tissue = connected == counts.argmax()
    front = np.argmax(tissue, axis=0)
    peaks = (dark == ndimage.maximum_filter(dark, size=5)) & (dark > 4) & tissue
    peaks[:8] = peaks[-8:] = False
    peaks[:, :8] = peaks[:, -8:] = False
    y, x = np.where(peaks)
    offsets_y, offsets_x = np.mgrid[-1:2, -1:2]
    weights = dark[y[:, None, None]+offsets_y, x[:, None, None]+offsets_x].clip(0)
    mass = weights.sum(axis=(1, 2))
    dx = (weights * offsets_x).sum(axis=(1, 2)) / mass
    dy = (weights * offsets_y).sum(axis=(1, 2)) / mass
    return np.column_stack((x+dx, y+dy)), y+dy-front[x]


def flow(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 11, 4, 5, 1.1, 0)


def interpolate(field, xy):
    # OpenCV remap has a limit of 32767 pixels per side. Here batches stay below that.
    return cv2.remap(field, xy[:, 0].astype("f4")[:, None],
                     xy[:, 1].astype("f4")[:, None], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)[:, 0]


def norm(v):
    return np.linalg.norm(v, axis=1)


def track(movie, out):
    """Write S1 phase-landmark tracks and hour-long texture displacements."""
    last = 156
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(movie))
    live = []
    count = 0
    with gzip.open(out/"phase_tracks.csv.gz","wt") as tracks, gzip.open(out/"phase_texture.csv.gz","wt") as tex:
        writer = csv.writer(tracks)
        writer.writerow(["frame","track_id","x","y","front_distance"])
        tw = csv.writer(tex)
        tw.writerow(["frame","track_id","dx","dy","inside"])
        for t in range(last+1):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Short movie at {t}")
            plane = cv2.addWeighted(bgr[:, :, 0], .5, bgr[:, :, 2], .5, 0)
            xy, depth = centers(plane)
            ids = np.full(len(xy), -1, dtype=int)
            if t:
                fw, bw = flow(prev_plane, plane), flow(plane, prev_plane)
                pf = prev_xy + interpolate(fw, prev_xy)
                qb = xy + interpolate(bw, xy)
                dist, j = cKDTree(xy).query(pf)
                rev_dist, i = cKDTree(prev_xy).query(qb)
                consistent = norm(pf + interpolate(bw, pf) - prev_xy) <= 1.5
                keep = (i[j] == np.arange(len(prev_xy))) & (dist <= 1.75) & (rev_dist[j] <= 1.75)
                keep &= consistent & (norm(xy[j]-prev_xy) <= 8)
                ids[j[keep]] = prev_ids[keep]
                for cohort in live:
                    pos = cohort["pos"]
                    pos += interpolate(fw, pos)
                    cohort["inside"] &= (pos[:,0] >= 8) & (pos[:,0] < plane.shape[1]-8)
                    cohort["inside"] &= (pos[:,1] >= 8) & (pos[:,1] < plane.shape[0]-8)
                    if cohort["t"]+6 == t:
                        for k, (dx, dy) in enumerate(pos-cohort["start"]):
                            tw.writerow([cohort["t"], cohort["ids"][k], dx, dy, int(cohort["inside"][k])])
                live = [c for c in live if c["t"]+6 > t]
            new = ids == -1
            ids[new] = np.arange(count, count+int(new.sum()))
            count += int(new.sum())
            for ident, (x, y), z in zip(ids, xy, depth):
                writer.writerow([t, ident, round(x, 5), round(y, 5), round(z, 4)])
            if 6 <= t <= 150 and t % 6 == 0:
                live.append(dict(t=t, start=xy.copy(), pos=xy.copy(), ids=ids.copy(),
                                 inside=np.ones(len(xy), dtype=bool)))
            prev_plane, prev_xy, prev_ids = plane, xy, ids
    cap.release()


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('movie', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    track(args.movie, args.output)
