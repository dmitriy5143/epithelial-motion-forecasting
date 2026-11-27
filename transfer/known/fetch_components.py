"""Fetch the author's MAT data, with content-range and archive MD5 checks."""
from concurrent.futures import ThreadPoolExecutor
import urllib.request as u, json, time, hashlib, os
from pathlib import Path
meta=json.loads(Path(__file__).resolve().with_name('heinrich_metadata.json').read_text())
def download(name,seed_parts=None):
 f=next(f for f in meta['files'] if f['key']==name)
 unit=8*1024*1024
 parts=Path('acquisition')/name;parts.mkdir(exist_ok=True,parents=True)
 lengths=[(a,min(a+unit,f['size'])) for a in range(0,f['size'],unit)]
 def fetch(task):
  a,e=task
  p=parts/f'{a:012d}.bin'
  if p.exists() and p.stat().st_size==e-a:return 
  for i in range(5):
   try:
    url=f['links']['self']+f'?range={a}-{e-1}'
    req=u.Request(url,headers={'Range':f'bytes={a}-{e-1}'})
    with u.urlopen(req,timeout=60) as resp:
     assert resp.headers['Content-Range']==f"bytes {a}-{e-1}/{f['size']}"
     val=resp.read()
    assert len(val)==e-a
    tmp=p.with_suffix('.part');tmp.write_bytes(val);tmp.rename(p);break
   except Exception as exc:
    if i==4:raise
    time.sleep(2+i*2)
 if seed_parts:
  lengths=[q for q in lengths if any(q[0]<b and q[1]>a for a,b in seed_parts)]
 with ThreadPoolExecutor(8) as pool:
  for i,r in enumerate(pool.map(fetch,lengths)):
   if i%12==0:print(name,i+1,'/',len(lengths),flush=True)
 if len(lengths)==(f['size']+unit-1)//unit:
  dh=hashlib.md5()
  for a,e in lengths:dh.update((parts/f'{a:012d}.bin').read_bytes())
  assert 'md5:'+dh.hexdigest()==f['checksum']
  (parts/'source_md5.txt').write_text(dh.hexdigest()+'\n')
if __name__=='__main__':
 import sys
 if sys.argv[1]=='uv':
  download('PIVunsmoothed.mat',[(0,128),(233502869,233503146),(1675899405,2171575265),(270,492570)])
 elif sys.argv[1]=='phase':
  for name in ['small_Phase.tif','Large_phase.tif','ellipse_4_1_phase.tif','ellipse_8_1_phase.tif']:
   download(name,[(0,8*1024*1024)])
 else:download(sys.argv[1])
