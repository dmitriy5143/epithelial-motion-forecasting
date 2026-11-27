"""Convert a locked native-plane roster to the same physical NCC measurement used for SSBD265."""
import argparse
from collections import OrderedDict
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import tifffile

from ncc import displacement, grid, issue_mask


def translated_pattern_test(image, y, x, h, r):
    # Diagnostic on the first image only; never transform the observations entering the calculation.
    eligible=issue_mask(image,y,x,h)
    rows=[]
    for dx,dy in ((0.,0.),(2.,-1.),(-2.,1.),(1.25,-.65)):
        affine=np.array([[1,0,dx],[0,1,dy]],dtype=float)
        shifted=cv2.warpAffine(image,affine,(image.shape[1],image.shape[0]),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
        moved=displacement(image,shifted,y,x,h,r)
        finite=eligible&np.isfinite(moved).all(axis=2)
        typical=np.median(moved[finite],axis=0) if finite.any() else np.full(2,np.nan)
        err=abs(typical-np.array([dx,dy]))
        rows.append(dict(dx=dx,dy=dy,texture_sites=int(finite.sum()),
                         median_error_x_px=float(err[0]) if np.isfinite(err[0]) else None,
                         median_error_y_px=float(err[1]) if np.isfinite(err[1]) else None,
                         pass_threshold=bool(max(err)<.25)))
    return rows


def extract(frames,times,pixel_um,group,source_ids):
    times=np.asarray(times,float)
    if len(times)<5 or not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):
        raise ValueError('Need at least 5 timed exposures in chronological order')
    if not np.isfinite(pixel_um) or pixel_um<=0:
        raise ValueError('Expected a positive isotropic scale in µm/px')
    previous=None; masks=[];velocity=[]; hash_by_frame=[]
    for j,img in enumerate(frames):
        raw=np.ascontiguousarray(img)
        if raw.ndim!=2 or raw.dtype.kind not in 'fui':
            raise ValueError('Expected a single two-dimensional native image plane')
        img=raw.astype(np.float32)
        if not np.isfinite(img).all():
            raise ValueError('Non-finite pixels in image')
        hash_by_frame.append(hashlib.sha256(raw.tobytes()).hexdigest())
        if j==0:
            y,x,h,r,pitch=grid(img.shape,pixel_um)
            if min(len(y),len(x))==0 or h*2+1<9 or r<2:
                raise ValueError('Physical template and search neighborhood do not fit the native grid')
            shifts=translated_pattern_test(img,y,x,h,r)
        else:
            if img.shape!=previous.shape:raise ValueError('Changing field of view')
            moved=displacement(previous,img,y,x,h,r)
            velocity.append((moved*(pixel_um/(times[j]-times[j-1]))).astype(np.float32))
        masks.append(issue_mask(img,y,x,h));previous=img
    if len(masks)!=len(times):raise ValueError('Frame count disagrees with time roster')
    fields=dict(velocity=np.asarray(velocity),issue_mask=np.asarray(masks),times_min=times,
                pixel_xy_um=np.array([pixel_um,pixel_um]),x_px=x,y_px=y,search_radius_px=r,
                group=group,source_ids=np.asarray(source_ids))
    receipt=dict(planes=len(times),native_shape=list(img.shape),pixel_um=pixel_um,grid_shape=[len(y),len(x)],
                 template_side_pixels=2*h+1,search_radius_pixels=r,pitch_pixels=pitch,
                 measured_template_um=(2*h+1)*pixel_um,axes='x right, y down',field_units='µm/min',
                 first_plane_known_shift=shifts,all_shift_checks_passed=all(row['pass_threshold'] for row in shifts),
                 min_interval_minutes=float(np.diff(times).min()),max_interval_minutes=float(np.diff(times).max()),
                 pixels_sha256_by_issued_exposure=hash_by_frame)
    return fields,receipt


def planes(rows,folder):
    """Keep one open input. TIFF page numbers are native zero-based IFD indices."""
    loaded=OrderedDict()
    try:
        for row in rows:
            p=(folder/row['path']).resolve()
            if p not in loaded:
                if loaded:
                    _,old=loaded.popitem()
                    if isinstance(old,tifffile.TiffFile):old.close()
                loaded[p]=np.load(p,mmap_mode='r',allow_pickle=False) if p.suffix.lower()=='.npy' else tifffile.TiffFile(p)
            container=loaded[p];i=int(row['index'])
            if i<0:raise ValueError('Negative frame index')
            if isinstance(container,tifffile.TiffFile):
                image=container.pages[i].asarray()
            else:
                image=container if container.ndim==2 and i==0 else container[i]
            yield image
    finally:
        for v in loaded.values():
            if isinstance(v,tifffile.TiffFile):v.close()


def main(roster,pixel_um,group,dest):
    with roster.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert len({(r['path'],r['index']) for r in rows})==len(rows)
    times=np.array([float(r['elapsed_min']) for r in rows])
    ids=[r['path']+'#'+r['index'] for r in rows]
    if dest.exists() or dest.with_suffix('.json').exists():raise FileExistsError(dest)
    fields,receipt=extract(planes(rows,roster.parent),times,pixel_um,group,ids)
    receipt['roster_sha256']=hashlib.sha256(roster.read_bytes()).hexdigest()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        file=Path(tmp)/'fields.npz'
        np.savez_compressed(file,**fields)
        receipt['output_field_sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
        file.rename(dest)
    dest.with_suffix('.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(dest,receipt['grid_shape'],receipt['planes'],receipt['all_shift_checks_passed'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('planes',type=Path,help='CSV: path,index,elapsed_min, one row for each retained unmodified native plane')
    parser.add_argument('result_npz',type=Path)
    parser.add_argument('--pixel-um',type=float,required=True)
    parser.add_argument('--condition',required=True)
    args=parser.parse_args();main(args.planes.resolve(),args.pixel_um,args.condition,args.result_npz.resolve())
