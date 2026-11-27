"""Independent raw-to-field check using SciPy and direct 2-D correlation on the original measurements."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import numpy as np
from scipy import ndimage
from scipy.io import loadmat

def rows(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))

def wolf(root):
    import tifffile
    result=[]
    for r in rows(root/'roster.csv'):
        path=root/r['path']
        with np.load(path) as z:
            v=z['velocity']; supports=z['issue_mask']; times=z['times_min']
            xx,yy=z['x_px'],z['y_px']; pixel=z['pixel_xy_um']
        meta=json.loads(path.with_suffix('.json').read_text())
        raw=root/'raw'/meta['file']
        with tifffile.TiffFile(raw) as tf:
            frac=tf.pages[0].tags['XResolution'].value
            assert frac==tf.pages[0].tags['YResolution'].value
            scale=frac[1]/frac[0]
        assert np.all(pixel==scale) and np.all(np.diff(times)==10)
        full=tifffile.memmap(raw,mode='r')
        y,x=[(k-1024)//2 for k in full.shape[1:]]
        assert list(meta['roi_xywh'])==[x,y,1024,1024]
        frames=full[:,y:y+1024,x:x+1024]
        radius=round(12/scale); h=round((31/scale-1)/2)
        assert len(frames)==len(supports) and np.array_equal(xx,yy)
        assert np.array_equal(xx,np.arange(h+radius,1024-h-radius,round(32/scale)))
        max_error=0.; samples=0
        rng=np.random.default_rng(33911)
        for t,plane in enumerate(frames):
            plane=np.array(plane,dtype='float64')
            dx=ndimage.sobel(plane,axis=1);dy=ndimage.sobel(plane,axis=0)
            energy=ndimage.uniform_filter(dx**2+dy**2,size=2*h+1)
            logs=np.log1p(energy[np.ix_(yy,xx)])
            levels=np.rint((logs-logs.min())*255/(logs.max()-logs.min())).astype('u1')
            hist=np.bincount(levels.ravel(),minlength=256)/levels.size
            p=np.cumsum(hist); mass=np.cumsum(hist*np.arange(256));between=np.zeros(256)
            eligible=(p>0)&(p<1-1e-12)
            between[eligible]=(mass[-1]*p[eligible]-mass[eligible])**2/(p[eligible]*(1-p[eligible]))
            binary=levels>np.argmax(between)
            expected=ndimage.binary_erosion(binary,structure=np.ones((3,3)))
            assert np.array_equal(supports[t],expected), (r['recording'],t,np.count_nonzero(supports[t]^expected))
            if t < len(frames)-1 and t%10==0:
                for node in rng.choice(supports[t].size,16,replace=False):
                    row,col=np.unravel_index(node,supports[t].shape)
                    cx,cy=xx[col],yy[row]
                    a=plane[cy-h:cy+h+1,cx-h:cx+h+1]
                    area=np.asarray(frames[t+1,cy-h-radius:cy+h+radius+1,cx-h-radius:cx+h+radius+1],dtype='float64')
                    if a.var()==0:
                        assert np.isnan(v[t,row,col]).all()
                        continue
                    a=a-a.mean()
                    candidates=np.lib.stride_tricks.sliding_window_view(area,a.shape)
                    centered=candidates-candidates.mean(axis=(2,3),keepdims=True)
                    prod=(centered*a).sum(axis=(2,3)); norms=np.sqrt((centered**2).sum(axis=(2,3))*(a**2).sum())
                    corr=np.divide(prod,norms,out=np.zeros_like(prod),where=norms>0)
                    py,px=np.unravel_index(np.argmax(corr),corr.shape)
                    off=[px-radius,py-radius]
                    for axis,k,line in ((0,px,corr[py]),(1,py,corr[:,px])):
                        if k not in (0,2*radius):
                            left,top,right=line[k-1:k+2]
                            curv=left-2*top+right
                            if curv<0: off[axis]+=float(np.clip((left-right)/(2*curv),-.5,.5))
                    delta=np.max(np.abs(np.array(off)-v[t,row,col]*10/scale))
                    max_error=max(max_error,delta);samples+=1
        assert max_error<.01
        result.append(dict(recording=r['recording'],mask_planes_compared=len(frames),mask_pixels_per_plane=supports[0].size,
                           all_masks_equal=True,correlation_windows_compared=samples,maximum_component_difference_px=float(max_error)))
    return result

def heinrich(root):
    acq=root/'acquisition'
    with (acq/'PIVunsmoothed.mat'/'000000000000.bin').open('rb') as f:header=f.read(128)
    roster=rows(root/'roster.csv')
    tokens=[r['token'] for r in roster]
    # Independently decode the small manifest from the original archive using SciPy's MATv5 reader.
    segments=json.loads((root/'piv_headers.json').read_text())
    def segment(name):
        for row in segments:
            if name.encode() in bytes.fromhex(row['header_hex']):
                return row
        raise KeyError(name)
    tok=segment('filetokens')
    def raw_extract(start,n):
        payload=b''
        while n:
            off=(start//8388608)*8388608
            with (acq/'PIVunsmoothed.mat'/f'{off:012d}.bin').open('rb') as f:
                f.seek(start-off);b=f.read(min(n,8388608-(start-off)))
            assert len(b)>0; payload+=b; start+=len(b); n-=len(b)
        return payload
    external=loadmat(io.BytesIO(header+raw_extract(tok['position'],8+tok['compressed_bytes'])),simplify_cells=True)
    assert list(external['filetokens'])==tokens
    output=[dict(recording=r['recording']) for r in roster]
    for i,comp in enumerate(('u','v')):
        # Let the standard library read the cell array. No shared code with the archive converter.
        with (acq/(comp+'.uncompressed')).open('rb') as f:
            data=io.BytesIO(header);data.seek(0,2)
            while block:=f.read(8<<20):data.write(block)
            data.seek(0);arr=loadmat(data,variable_names=[comp])[comp].ravel(order='F')
        assert len(arr)==len(roster)
        for j,(native,r) in enumerate(zip(arr,roster)):
            with np.load(root/r['path']) as z:
                field=z['velocity'][...,i];mask=z['issue_mask'];ts=z['times_min']
                assert mask.all() and np.all(np.diff(ts)==20)
                assert np.all(z['pixel_xy_um']==3.65)
                assert np.array_equal(z['x_px'],16+np.arange(native.shape[1])*16)
                assert np.array_equal(z['y_px'],16+np.arange(native.shape[0])*16)
            converted=np.moveaxis(native,2,0)/60
            assert np.array_equal(field,converted,equal_nan=True), r['recording']
            output[j][comp+'_elements']=int(field.size)
            output[j][comp+'_finite']=int(np.isfinite(field).sum())
        del data,arr
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',choices=['wolf','heinrich']);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();result={'wolf':wolf,'heinrich':heinrich}[a.dataset](a.root.resolve())
    a.output.write_text(json.dumps(result,indent=2)+'\n')
