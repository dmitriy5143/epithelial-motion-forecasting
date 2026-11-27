"""Losslessly extract chosen MATLAB cells from byte-ranges, checking zlib integrity and MAT tags."""
from pathlib import Path
import zlib,struct,hashlib,json
import numpy as np
from scipy.io import loadmat
import io
root=Path(__file__).resolve().parent
chunks=root/'acquisition'/'PIVunsmoothed.mat'
N=8388608
def raw_chunks(off,sz):
 while sz:
    fpos=off//N*N
    take=min(sz,N-(off-fpos))
    with (chunks/f'{fpos:012d}.bin').open('rb') as src:
        src.seek(off-fpos);data=src.read(take)
    assert len(data)==take;yield data;sz-=take;off+=take
def extract(i,name):
 item=json.loads((root/'piv_headers.json').read_text())[i]
 sz=item['compressed_bytes'];off=item['position']
 assert struct.unpack('<II',b''.join(raw_chunks(off,8)))==(15,sz)
 dst=root/'acquisition'/(name+'.uncompressed')
 z=zlib.decompressobj();dh=hashlib.sha256()
 with dst.with_suffix('.pending').open('wb') as out:
    for chunk in raw_chunks(off+8,sz):
       dh.update(chunk);out.write(z.decompress(chunk))
    out.write(z.flush())
 assert z.eof and not z.unused_data and not z.unconsumed_tail
 dst.with_suffix('.pending').rename(dst)
 return dh.hexdigest()
def tag(buf,pos):
 t,sz=struct.unpack_from('<II',buf,pos)
 if t>>16: return t&65535,t>>16,pos+4,pos+8
 return t,sz,pos+8,pos+8+((sz+7)//8)*8
def cells(name):
 data=np.memmap(root/'acquisition'/(name+'.uncompressed'),dtype='u1',mode='r')
 typ,sz,start,end=tag(data,0);assert typ==14 and len(data)==end
 pos=start
 for _ in range(3):typ,sz,start,pos=tag(data,pos)
 assert bytes(data[start:start+sz]).decode()==name
 for j in range(68):
    t,sz,start,nxt=tag(data,pos);assert t==14
    pos=start
    _,_,_,pos=tag(data,pos); typ,sz,start,pos=tag(data,pos)
    dims=np.frombuffer(data,dtype='<i4',count=sz//4,offset=start)
    _,_,_,pos=tag(data,pos);typ,sz,start,pos=tag(data,pos)
    val=np.ndarray(tuple(dims),dtype={9:'<f8',2:'u1',16:'S1',4:'<u2'}[typ],buffer=data,offset=start,order='F')
    assert nxt==pos
    yield val
def tokens():
 mat=loadmat(io.BytesIO(b''.join(raw_chunks(0,128))+b''.join(raw_chunks(233502869,277))),simplify_cells=True)
 return list(mat['filetokens'])
if __name__=='__main__':
 import concurrent.futures
 metadata=json.loads((root/'piv_headers.json').read_text())
 pairs=[(i,n) for n in ['u','v','disFromEdge'] for i,row in enumerate(metadata) if bytes.fromhex(row['header_hex']).find(n.encode()+b'\0')>=0 and (n not in ['u','v'] or b'\x01\x00\x01\x00'+n.encode()+b'\0' in bytes.fromhex(row['header_hex']))]
 assert len(pairs)==3
 with concurrent.futures.ThreadPoolExecutor(3) as ex:
    result=list(ex.map(lambda q:extract(*q),pairs))
 (root/'archive_components.json').write_text(json.dumps(dict(zip([p[1] for p in pairs],result)),indent=2)+'\n')
 print([(name,next(cells(name)).shape) for i,name in pairs]);print(tokens()[:4])
