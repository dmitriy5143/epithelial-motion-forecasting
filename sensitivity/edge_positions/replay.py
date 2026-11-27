"""Recompute target-coordinate and endpoint-identity sensitivities on the three archived Edge films."""
from pathlib import Path
import argparse
import csv
import numpy as np

from core import calculate_bound, distances_squared, identity_stress

HERE = Path(__file__).resolve().parent
METHODS=('validation_selected_selector','ridge_continuous')


def save(records,file):
    with file.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main(out, packets):
    tables={'location_sensitivity':[],'endpoint_id_sensitivity':[],'oracle_bound':[]}
    source=packets
    for film in ('03','10','11'):
        with np.load(HERE/'geometry'/(film+'.npz')) as z:
            geometry={key:z[key] for key in z.files}
        ids=geometry['ids']
        observed={tuple(key):i for i,key in enumerate(ids)}
        n=len(ids)
        assert len(observed)==n
        columns={name:[] for name in (*METHODS,'target','oracle64','proposal','position')}
        for seed in (7,42,123):
            for mc in (0,100000,200000):
                with np.load(source/f'seed{seed}_movie{film}_mc{mc}.npz') as z:
                    keys=[s.split('|') for s in z['example_id']]
                    assert len(set(z['example_id']))==len(keys)==9000 and all(m==film for m,_,_ in keys)
                    columns['position'].append(np.array([observed[(int(c),int(t))] for _,c,t in keys]))
                    for method in (*METHODS,'target','oracle64','proposal'):
                        columns[method].append(z[method].astype(float))
        data={k:np.concatenate(v) for k,v in columns.items()}
        choice=data['position']
        assert len(np.unique(choice))==n
        start,end=ids[choice],ids[choice]+[0,6]
        real=(geometry['end_position']-geometry['start_position'])[choice]
        target,base=data['target'],data['proposal']
        gap_target=np.max(np.abs(real-target))
        assert gap_target<1e-5
        base_rmse=distances_squared(base,target).mean()**.5
        oracle_rmse=distances_squared(data['oracle64'],target).mean()**.5
        tables['oracle_bound'].append(dict(film=film,n_terms=len(target),unique_origins=n,base_rmse_px=base_rmse,
                                           oracle_rmse_px=oracle_rmse,necessary_radius_at_least_px=(base_rmse-oracle_rmse)/4,
                                           target_source_max_component_difference_px=gap_target))
        nodes,node_index=np.unique(np.vstack((start,end)),axis=0,return_inverse=True)
        frames,frame_index=np.unique(np.r_[start[:,1],end[:,1]],return_inverse=True)
        for name in METHODS:
            pred=data[name]
            gap=(distances_squared(pred,target)-distances_squared(base,target)).mean()
            for label,groups,idx in [('cell_position',nodes,node_index.ravel()),
                                     ('common_frame_translation',frames,frame_index)]:
                result=calculate_bound(groups,idx[:len(target)],idx[len(target):],target,pred,base,gap)
                tables['location_sensitivity'].append(dict(film=film,method=name,scope=label,base_rmse_px=base_rmse,
                                                            method_rmse_px=distances_squared(pred,target).mean()**.5,
                                                            original_mse_gap_px2=gap,**result))
            swapped=identity_stress(geometry['pair'][choice],geometry['swapped_endpoint_delta'][choice],
                                    int(geometry['n_supported_pairs']),choice,target,pred,base,gap)
            tables['endpoint_id_sensitivity'].append(dict(film=film,method=name,original_mse_gap_px2=gap,**swapped))
    out.mkdir(parents=True,exist_ok=True)
    for name,t in tables.items():
        save(t,out/(name+'.csv'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--packets',type=Path,default=HERE.parents[1]/'study/modules/historical/input',help='Directory containing the 27 issued Edge forecast packets')
    args=parser.parse_args(); main(args.output,args.packets)
