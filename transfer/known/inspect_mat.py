import json,struct,zlib,time,urllib.request
from pathlib import Path
S=2650029105
url='https://zenodo.org/records/3858845/files/PIVunsmoothed.mat'
def block(a,b):
 for i in range(4):
  try:
   r=urllib.request.urlopen(urllib.request.Request(url+f'?bytes={a}-{b}',headers={'Range':f'bytes={a}-{b}'}),timeout=15)
   assert r.headers['Content-Range']==f'bytes {a}-{b}/{S}'
   return r.read()
  except Exception:
   if i==3:raise
   time.sleep(1+i)
rows=[]
pos=128
while pos+8<S:
 data=block(pos,min(pos+16383,S-1));kind,n=struct.unpack_from('<II',data,0)
 if kind!=15:print(kind,pos);break
 x=zlib.decompressobj().decompress(data[8:],16384)
 print(pos,n,x[:100],flush=True)
 rows.append({'position':pos,'compressed_bytes':n,'header_hex':x[:130].hex()})
 pos+=8+n
Path('piv_headers.json').write_text(json.dumps(rows,indent=2))
