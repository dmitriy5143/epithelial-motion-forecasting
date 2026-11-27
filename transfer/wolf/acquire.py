"""Download the two representative phase-contrast stacks and verify the depositor's checksums."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,time
from pathlib import Path
import requests
P=Path(__file__).resolve().parent
files=json.loads((P/'deposit.json').read_text())['files']
dest=P/'raw'
dest.mkdir(exist_ok=True)
def download(f):
    path=dest/f['key']
    url=f['links']['self']
    total=f['size']; b=8*1024*1024
    if path.exists() and path.stat().st_size==total:
        with path.open('rb') as inp:
            if hashlib.file_digest(inp,'md5').hexdigest()==f['checksum'].split(':')[-1]:return
    partial=path.with_suffix('.partial'); chunks=path.with_suffix('.progress')
    done=set(chunks.read_text().splitlines()) if chunks.exists() and partial.exists() else set()
    with partial.open('r+b' if partial.exists() else 'w+b') as out:
        out.truncate(total)
        def get(start):
            end=min(start+b,total)-1
            for attempt in range(4):
                try:
                    u=url+'?chunkstart='+str(start)
                    resp=requests.get(u,headers={'Range':f'bytes={start}-{end}'},timeout=55)
                    resp.raise_for_status()
                    if resp.status_code!=206 or resp.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}' or len(resp.content)!=end-start+1:
                        raise RuntimeError(f'Bad byte interval {resp.status_code} {resp.headers.get("Content-Range")}')
                    os.pwrite(out.fileno(),resp.content,start)
                    return start
                except (requests.RequestException,RuntimeError):
                    if attempt==3:raise
                    time.sleep(0.5*(attempt+1))
        with ThreadPoolExecutor(3) as exe,chunks.open('a',buffering=1) as receipt:
            for i in exe.map(get,(s for s in range(0,total,b) if str(s) not in done)):
                receipt.write(str(i)+'\n')
    with partial.open('rb') as inp: digest=hashlib.file_digest(inp,'md5').hexdigest()
    assert digest==f['checksum'].split(':')[-1],digest
    partial.rename(path)
    print(path.name,total,digest,flush=True)
selected=[f for f in files if 'tissue phase' in f['key'].lower()]
assert len(selected)==2
with ThreadPoolExecutor(2) as ex: list(ex.map(download,selected))
