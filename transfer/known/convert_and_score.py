"""Checked conversion of the author's unsmoothed Eulerian velocity to the frozen common pipeline."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import os,sys,json,hashlib
import numpy as np,pandas as pd
from unpack import root,cells,tokens
sys.path.insert(0,str(root.parent/'pipeline'))
import score
sys.path.insert(0, str(root.parent))
from verify_protocols import verify
def convert():
    metadata=pd.read_csv(root/'roster.csv')
    verify()
    assert list(metadata.token)==tokens()
    qa=json.loads((root/'measurement_validation.json').read_text())
    assert len(qa)==2 and all(all(.75<val<1.25 for val in np.array(r['slopes_um_per_hour_per_pixel_xy'])/10.95) and min(r['component_correlations_xy'])>.65 and .9<r['median_kymo_to_archive_magnitude_ratio']<1.1 for r in qa)
    fm=root/'fields';fm.mkdir(exist_ok=True)
    for token,u,v in zip(tokens(),cells('u'),cells('v'),strict=True):
        assert v.shape==u.shape and u.ndim==3
        ny,nx,nt=u.shape
        field=np.stack((u.transpose(2,0,1),v.transpose(2,0,1)),axis=-1)/60.
        assert not np.isinf(field).any()
        zz=np.isfinite(field)
        assert (zz[...,0]==zz[...,1]).all()
        dest=fm/(token+'.npz')
        with TemporaryDirectory(dir=fm) as tmp:
          staged=Path(tmp)/dest.name
          np.savez_compressed(staged,velocity=field,times_min=np.arange(nt+1,dtype=float)*20,
              issue_mask=np.ones((nt+1,ny,nx),dtype=bool),x_px=16+np.arange(nx)*16,y_px=16+np.arange(ny)*16,
              pixel_xy_um=np.array([3.65,3.65]))
          staged.replace(dest)
def task(record):
    model=json.loads((score.HERE/'inputs/scalar.json').read_text())
    control=json.loads((score.HERE/'inputs/controls.json').read_text())
    with np.load(score.HERE/'inputs/donors.npz') as z:pools=[score.zvec(z['bin'+str(i)]) for i in range(3)]
    rec=record.copy();rec['path']=str(root/record['path'])
    out=score.score_record(rec,model,control,pools)
    return record['recording'],out
def evaluate(workers):
    records=pd.read_csv(root/'roster.csv',dtype=str,keep_default_na=False).to_dict('records')
    with ProcessPoolExecutor(workers) as ex:
        scored={}
        for name,vals in ex.map(task,records):
            scored[name]=vals
            if len(scored)%8==0:print('scored',len(scored),'of',len(records),flush=True)
    score.score_record=lambda rec,m,c,p: scored.pop(rec['recording'])
    score.main(root/'roster.csv',root/'results')
    assert not scored
if __name__=='__main__':
 if sys.argv[1]=='convert':convert()
 elif sys.argv[1]=='score':evaluate(int(sys.argv[2]))
