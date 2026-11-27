"""Recreate and check the recorded tissue roster from the authors’ baseline measurements."""
from pathlib import Path
import re
from scipy.io import loadmat
import pandas as pd
base=Path(__file__).resolve().parent
data=loadmat(base/'t0SummaryStats.mat',simplify_cells=True)
out=[]
for token,area,den in zip(data['filetokenst0'],data['areaMMt0'],data['densityto'],strict=True):
    group,dish,size,rep=re.fullmatch(r'(F[0-9]+)(d[0-9]+)([LSsl])([0-9]+)',token).groups()
    out.append(dict(recording='Heinrich_'+token,token=token,condition='small' if size.lower()=='s' else 'large',acquisition_date='unspecified',culture_id='not_reported',analysis_group=group,source_dish_code=group+dish,initial_area_mm2=area,initial_density_cells_per_mm2=den,author_middle_density=bool(2350<den<3050),measurement='author adjacent-pair unsmoothed Eulerian two-component PIV',path='fields/'+token+'.npz'))
df=pd.DataFrame(out)
assert len(df)==68 and df.recording.is_unique
if df.to_csv(index=False).encode() != (base/'roster.csv').read_bytes():
    raise ValueError("Reconstructed tissue roster differs from the prespecified list")
print("Verified all 68 tissue identifiers, starting conditions and source group assignments.")
