"""Extract compact audit inputs from the original, unmodified LaChance Edge XML archive."""
import argparse
import hashlib
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile
import numpy as np

from core import pair_options

HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = 'f94eb5442d6c0b28233def32f4d5a94d5d99b492b535114b9207c714b9ac29cf'


def tracks(archive, film):
    sequences = []
    root = ElementTree.fromstring(archive.read(f'short_edge_XMLs/{film}_Tracks.xml'))
    assert root.attrib['timeUnits']=='frame' and root.attrib['spaceUnits']=='pixel'
    for cell in root.findall('particle'):
        values = [(int(s.attrib['t']),float(s.attrib['x']),float(s.attrib['y'])) for s in cell]
        assert len(values) == int(cell.attrib['nSpots'])
        sequences.append(np.array(values))
    assert len(sequences)==int(root.attrib['nTracks'])
    values=np.concatenate(sequences)
    assert np.isfinite(values).all()
    return np.repeat(np.arange(1,len(sequences)+1),[len(v) for v in sequences]),values[:,0].astype(int),values[:,1:]


def main(archive_path, dest, packets):
    dest.mkdir(parents=True,exist_ok=True)
    with archive_path.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==SOURCE_SHA256
    with ZipFile(archive_path) as archive:
        for film in ('03','10','11'):
            track,time,xy=tracks(archive,film)
            index={k:i for i,k in enumerate(zip(track,time))}
            keep=set()
            for seed in (7,42,123):
                for mc in (0,100000,200000):
                    with np.load(packets/f'seed{seed}_movie{film}_mc{mc}.npz') as a:
                        keep.update(a['example_id'])
            ids=sorted([tuple(int(x) for x in label.split('|')[1:]) for label in keep])
            starts=np.array([index[(c,t)] for c,t in ids])
            ends=np.array([index[(c,t+6)] for c,t in ids])
            pairs,offsets,count=pair_options(track,time,xy,ends)
            np.savez_compressed(dest/(film+'.npz'),ids=np.array(ids,dtype=np.int32),start_position=xy[starts],
                                end_position=xy[ends],pair=pairs.astype(np.int32),swapped_endpoint_delta=offsets,
                                n_supported_pairs=count)
            print(film,len(keep),count)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--packets',type=Path,default=HERE.parents[1]/'study/modules/historical/input')
    args=parser.parse_args()
    main(args.archive,args.output,args.packets)
