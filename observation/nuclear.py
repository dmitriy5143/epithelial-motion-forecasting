"""Frame-local fluorescent nuclear centers and two gap-free association rules."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


def detect(g, conf):
    small = cv2.GaussianBlur(g.astype(np.float32), (0, 0), conf["sigma_inner"])
    broad = cv2.GaussianBlur(g.astype(np.float32), (0, 0), conf["sigma_outer"])
    dog = small - broad
    maxima = dog == cv2.dilate(dog, np.ones((3, 3), np.uint8))
    b = conf["border_px"]
    good = maxima & (dog >= conf["min_response"]) & (small >= conf["min_local_green"])
    good[:b] = good[-b:] = False
    good[:, :b] = good[:, -b:] = False
    y, x = np.where(good)
    height = dog[y, x]
    order = np.lexsort((x, y, -height))
    xy = []
    bins = defaultdict(list)
    rad = conf["min_center_distance"]
    for k in order:
        px, py = int(x[k]), int(y[k])
        bx, by = int(px // rad), int(py // rad)
        nearby = [v for i in range(-1, 2) for j in range(-1, 2) for v in bins.get((bx+i, by+j), ())]
        if any((px-hx)**2+(py-hy)**2 < rad**2 for hx, hy in nearby):
            continue
        bins[bx,by].append((px,py))
        xy.append((px,py))
    # Local center of intensity. Percentile background fit is current-frame-only.
    xy = np.array(xy, dtype=int).reshape(-1, 2)
    if not len(xy):
        return xy.astype(float)
    rr = conf["centroid_patch_radius"]
    dy, dx = np.mgrid[-rr:rr+1, -rr:rr+1]
    patches = g[xy[:,1,None,None]+dy, xy[:,0,None,None]+dx].astype(float)
    low = np.percentile(patches, conf["centroid_background_percentile"], axis=(1,2),keepdims=True)
    wt = np.maximum(0, patches-low)
    norm = np.maximum(wt.sum((1,2)),1e-10)
    offset = np.stack([(wt*dx).sum((1,2))/norm,(wt*dy).sum((1,2))/norm],axis=1)
    cap = np.maximum(1,np.linalg.norm(offset,axis=1)/conf["maximum_centroid_refinement"])
    centers = xy + offset/cap[:,None]
    return centers[np.lexsort((centers[:,0], centers[:,1]))]


def links(a, b, prev, cur, method, cfg):
    eligible = np.arange(len(a))
    fpos = a
    if not len(a) or not len(b):
        return {},dict(prev=len(a), present=len(b), flow_pass=0, linked=0)
    if method == "primary":
        origin = a.astype(np.float32).reshape(-1,1,2)
        args = dict(winSize=(cfg["window_px"],)*2, maxLevel=cfg["max_pyramid_level"],
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,cfg["max_iter"],cfg["eps"]))
        dest, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, origin, None, **args)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, dest, None, **args)
        fb = np.linalg.norm((back-origin)[:,0,:], axis=1)
        eligible = np.flatnonzero(st[:,0].astype(bool) & st2[:,0].astype(bool)
                                  & (fb <= cfg["max_roundtrip_error_px"]))
        fpos = dest[eligible,0,:].astype(float)
    if not len(eligible):
        return {},dict(prev=len(a), present=len(b), flow_pass=0, linked=0)
    dist, candidates = cKDTree(b).query(fpos)
    _, reverse = cKDTree(fpos).query(b)
    match = np.where((reverse[candidates]==np.arange(len(eligible)))
                     & (dist <= cfg.get("max_prediction_residual_px",cfg["max_observed_step_px"]))
                     & (np.linalg.norm(b[candidates]-a[eligible],axis=1)<=cfg["max_observed_step_px"]))[0]
    return {int(candidates[i]):int(eligible[i]) for i in match},dict(
        prev=len(a), present=len(b), flow_pass=len(eligible), linked=len(match))


def track(movie, out):
    """Write one row per detection with independently linked temporal identifiers."""
    config = json.loads(Path(__file__).with_name('nuclear_protocol.json').read_text())
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(movie))
    previous = np.empty((0, 2))
    previous_image = None
    track_ids = {'primary': [], 'geometry': []}
    allocated = dict.fromkeys(track_ids, 0)
    with gzip.open(out / 'nuclear_tracks.csv.gz', 'wt', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['frame', 'primary', 'x', 'y', 'detection_id', 'geometry'])
        for frame in range(config['frame_start'], config['frame_end'] + 1):
            ok, image = cap.read()
            if not ok or list(image.shape[:2]) != config['shape_yx']:
                raise ValueError(f'Cannot decode the expected S2 dimensions at frame {frame}')
            green = np.ascontiguousarray(image[:, :, 1])
            current = detect(green, config['detector'])
            for method in track_ids:
                previous_for_current, _ = links(previous, current, previous_image, green, method, config[method])
                current_ids = []
                for i in range(len(current)):
                    if i in previous_for_current:
                        current_ids.append(track_ids[method][previous_for_current[i]])
                    else:
                        allocated[method] += 1
                        current_ids.append(allocated[method])
                track_ids[method] = current_ids
            for i, (x, y) in enumerate(current):
                writer.writerow((frame, track_ids['primary'][i], round(x, 4), round(y, 4), i, track_ids['geometry'][i]))
            previous, previous_image = current, green
        if cap.read()[0]:
            raise ValueError('S2 contains more frames than the deposited movie')
    cap.release()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('movie', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    track(args.movie, args.output)
