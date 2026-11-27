"""Optionally reconstruct SSBD265 numerical fields from the authors' 273 original TIFFs."""
import argparse
import csv
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

import cv2
import numpy as np
import tifffile

HERE=Path(__file__).resolve().parent
cv2.setNumThreads(1)


def grid(shape, size):
    h = round((31 / size - 1) / 2)
    r = round(12 / size)
    pitch = round(32 / size)
    yy, xx = [np.arange(h+r, length-h-r, pitch) for length in shape]
    return yy, xx, h, r, pitch


def issue_mask(image, yy, xx, h):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    size = (2*h+1, 2*h+1)
    power = cv2.boxFilter(gx*gx + gy*gy, -1, size, normalize=True)
    logs = np.log1p(power[np.ix_(yy, xx)])
    levels = cv2.normalize(logs, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    _, roi = cv2.threshold(levels, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return cv2.erode(roi, np.ones((3, 3), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def offset(left, center, right):
    curvature = left - 2*center + right
    if curvature >= 0:
        return 0.
    return max(-0.5, min(0.5, 0.5*(left-right)/curvature))


def displacement(a, b, yy, xx, h, r):
    out = np.full((len(yy), len(xx), 2), np.nan, np.float32)
    for iy, y in enumerate(yy):
        for ix, x in enumerate(xx):
            template = a[y-h:y+h+1, x-h:x+h+1]
            low, high, _, _ = cv2.minMaxLoc(template)
            if low == high:
                continue
            search = b[y-h-r:y+h+r+1, x-h-r:x+h+r+1]
            corr = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, _, _, (cx, cy) = cv2.minMaxLoc(corr)
            dx, dy = cx-r, cy-r
            if 0 < cx < 2*r:
                dx += offset(*map(float, corr[cy, cx-1:cx+2]))
            if 0 < cy < 2*r:
                dy += offset(*map(float, corr[cy-1:cy+2, cx]))
            out[iy, ix] = dx, dy
    return out



def obtain(row, root, fetch):
    target = root / row['local_path']
    expected = row['sha256']
    if target.is_file():
        with target.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() == expected:
                return target
    if not fetch:
        raise ValueError(f"Missing or incorrect source image {target}; rerun with --fetch.")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(row['url'], timeout=90) as stream:
                content = stream.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Source SHA-256 mismatch for {row['url']}")
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                handle.write(content)
                staged = Path(handle.name)
            staged.replace(target)
            return target
        except OSError:
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def original(row,root,fetch):
    target=obtain(row,root,fetch)
    frame=tifffile.imread(target)
    assert frame.shape==(550,672) and frame.dtype==np.uint16
    return frame.astype(np.float32)


def main(root,destination,fetch,compare):
    destination.mkdir(parents=True,exist_ok=True)
    with (HERE/'ssbd_tiffs.csv').open() as stream:
        allrows=list(csv.DictReader(stream))
    if fetch:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda r: obtain(r, root, True), allrows))
    for date in ('20220405','20220406','20220410'):
        rows=sorted((r for r in allrows if r['date']==date),key=lambda r:int(r['frame']))
        ids=np.array([int(r['frame']) for r in rows])
        np.testing.assert_array_equal(ids,np.arange(1,182,2))
        timestamps=np.array([int(r['create_julian_day_native'])*86400000+int(r['create_ms_since_midnight_native']) for r in rows])
        times=(timestamps-timestamps[0])/60000
        scales=np.array([[float(r['calibration_x_um_per_pixel']),float(r['calibration_y_um_per_pixel'])] for r in rows])
        assert np.all(scales==scales[0,0]) and np.all(np.diff(times)>0)
        xx=yy=previous=None; velocities=[]; masks=[]
        for j,r in enumerate(rows):
            current=original(r,root,fetch)
            if j==0:
                yy,xx,h,search,_=grid(current.shape,scales[0,0])
            else:
                disp=displacement(previous,current,yy,xx,h,search)
                velocities.append((disp*(scales[0,0]/(times[j]-times[j-1]))).astype(np.float32))
            masks.append(issue_mask(current,yy,xx,h))
            previous=current
        fields=dict(velocity=np.array(velocities),issue_mask=np.array(masks),times_min=times,
                    group='WT',x_px=xx,y_px=yy,pixel_xy_um=scales[0],source_tiff_ids=ids)
        filename=f'SSBD265_{date}.npz'
        target=destination/filename
        if compare:
            with np.load(compare/filename) as expected:
                assert set(expected.files)==set(fields)
                for key,value in fields.items():
                    if key=='velocity':
                        np.testing.assert_allclose(value,expected[key],rtol=2e-5,atol=2e-6,equal_nan=True)
                        gap=float(np.nanmax(np.abs(value-expected[key])))
                    else:
                        np.testing.assert_array_equal(value,expected[key])
            print(f'{date}: 91 TIFF hashes, mask/time/grid match, max velocity difference {gap:.8g} µm/min',flush=True)
        np.savez_compressed(target,**fields)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_cache',type=Path,help='Directory containing or receiving raw/YYYYMMDD/CFP/…')
    parser.add_argument('output_directory',type=Path)
    parser.add_argument('--fetch',action='store_true',help="Fetch missing TIFFs directly from the authors' SSBD repository")
    parser.add_argument('--compare',type=Path,help='Directory with existing numerical field files for validation')
    args=parser.parse_args();main(args.raw_cache,args.output_directory,args.fetch,args.compare)
