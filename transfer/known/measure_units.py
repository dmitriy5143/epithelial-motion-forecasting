"""Compare native velocities to phase displacements, without any forecast predictions."""
from pathlib import Path
import sys,json,io
import numpy as np,pandas as pd,cv2,tifffile as tf
from scipy.io import loadmat
from scipy.stats import pearsonr
from unpack import root,cells,tokens
sys.path.insert(0,str(root.parent/'pipeline'));from ncc import offset
source=root/'acquisition'
cv2.setNumThreads(1)
k=loadmat(io.BytesIO(b''.join(p.read_bytes() for p in sorted((source/'Kymographs.mat').glob('*.bin')))),simplify_cells=True)
rows=[]; lagrows=[]
for phase,mask in [('small_Phase.tif','small_mask.tif'),('Large_phase.tif','large_mask.tif')]:
    b=tf.imread(source/mask/'000000000000.bin',key=0)
    a=np.count_nonzero(~b)*1.825**2/1e6
    ids=np.flatnonzero(np.isclose(k['areaMMt0'],a,rtol=0,atol=1e-9));assert len(ids)==1
    i=ids[0]; token=tokens()[i]
    assert k['filetokenst0'][i]==k['filetokens_PIV'][i]==token
    u=next(x for j,x in enumerate(cells('u')) if j==i);v=next(x for j,x in enumerate(cells('v')) if j==i)
    with tf.TiffFile(io.BytesIO(b''.join(x.read_bytes() for x in sorted((source/phase).glob('*.bin'))[:6]))) as tif:
        frames=np.stack([tif.pages[i].asarray() for i in range(13)])
    yy,xx=np.indices(u.shape[:2]);ok=(yy%3==0)&(xx%3==0)&np.isfinite(u[:,:,:12]).all(axis=2)
    iy,ix=np.where(ok);Y,X=16+16*iy,16+16*ix
    raw=np.zeros((len(ix),12,2))
    for z,(px,py) in enumerate(zip(X,Y)):
        for t in range(12):
            h,r=15,8; patch=frames[t,py-h:py+h+1,px-h:px+h+1]
            search=frames[t+1,py-h-r:py+h+r+1,px-h-r:px+h+r+1]
            corr=cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
            _,_,_,(cx,cy)=cv2.minMaxLoc(corr)
            dx,dy=cx-r,cy-r
            if 0<cx<2*r:dx+=offset(*map(float,corr[cy,cx-1:cx+2]))
            if 0<cy<2*r:dy+=offset(*map(float,corr[cy-1:cy+2,cx]))
            raw[z,t]=[dx,dy]
    ar=np.stack([u[iy,ix,:12],v[iy,ix,:12]],axis=-1)
    expected_raw=raw*3.65*3
    rmse=lambda a,b:float(np.mean((a-b)**2)**.5)
    slopes=[float(np.sum(raw[:,:,c]*ar[:,:,c])/np.sum(raw[:,:,c]**2)) for c in range(2)]
    rs=[float(np.corrcoef(raw[:,:,c].ravel(),ar[:,:,c].ravel())[0,1]) for c in range(2)]
    res=dict(tissue=token,phase=phase,area_mask_match_mm2=a,raw_pairs=12,locations=len(raw),phase_um_per_pixel=3.65,native_dt_minutes=20,expected_um_per_hour_per_pixel_per_pair=10.95,slopes_um_per_hour_per_pixel_xy=slopes,component_correlations_xy=rs,source_raw_component_rmse_um_h=rmse(expected_raw,ar))
    nxy=u.shape[0];y,x=np.indices((nxy,nxy));R=np.hypot(y-(nxy-1)/2,x-(nxy-1)/2)
    av=[];source_k=k['vMagKymoFromCenter'][:,:,i]
    for rr in range(4,25):
      mask_r=(R>rr-1)&(R<=rr)
      A=np.nanmean(np.hypot(u[mask_r],v[mask_r]),axis=0)
      av.append([np.nanmedian(A),np.nanmedian(source_k[:,rr-1])])
    av=np.array(av);res['median_kymo_to_archive_magnitude_ratio']=float(np.nanmedian(av[:,1]/av[:,0]))
    # Is the source field closer to the same raw interval than the previous/next one?
    # Angular comparison, normalized across time at each spatial location, independently of scale.
    center=expected_raw-expected_raw.mean(axis=1,keepdims=True);a_center=ar-ar.mean(axis=1,keepdims=True)
    for lag in [-1,0,1]:
      lagrows.append(dict(tissue=token,lag_raw_vs_archived=lag,within_location_correlation=float(np.corrcoef(a_center[:,1:-1].ravel(),center[:,1+lag:11+lag].ravel())[0,1]),rmse_um_h=rmse(ar[:,1:-1],expected_raw[:,1+lag:11+lag])))
    windows=np.column_stack([center[:,off:off+10].ravel() for off in (0,1,2)])
    betas=np.linalg.lstsq(windows,a_center[:,1:-1].ravel(),rcond=None)[0]
    res['aligned_raw_temporal_filter_coefficients_previous_same_next']=betas.tolist()
    res['centered_three_frame_raw_component_rmse_um_h']=rmse(ar[:,1:-1],(expected_raw[:,:-2]+expected_raw[:,1:-1]+expected_raw[:,2:])/3)
    rows.append(res)
(root/'measurement_validation.json').write_text(json.dumps(rows,indent=2)+'\n')
pd.DataFrame(lagrows).to_csv(root/'measurement_timing.csv',index=False)
print(rows,lagrows,flush=True)
