"""Frozen NCC and current-frame mask implementation from modules/forecast/rebuild_ssbd.py."""
import cv2
import numpy as np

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
