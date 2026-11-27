"""Standalone time-window sensitivity from film-, fit- and frame-level squared error totals."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from math import sqrt


def main(output):
    inputs=Path(__file__).resolve().parent/"frame_sse.csv"
    output.mkdir(parents=True,exist_ok=True)
    methods=("proposal","ridge_continuous","validation_selected_selector")
    by_recording=defaultdict(list)
    with inputs.open() as stream:
        for row in csv.DictReader(stream):
            by_recording[row["series"],row["movie"],int(row["fit"])].append(row)
    assert sorted({movie for panel,movie,fit in by_recording})==["03","10","11","12","13","14","15","16"]
    assert len(by_recording)==48
    items=[]
    for (panel,movie,fit),rows in sorted(by_recording.items()):
        assert len({r["frame"] for r in rows})==len(rows)
        for support in ("all_available","18_24"):
            sel=[r for r in rows if support=="all_available" or 18<=int(r["frame"])<=24]
            if support=="18_24":
                assert len(sel)==7
            for weighting in ("origin","frame"):
                vals={}
                for m in methods:
                    if weighting=="origin":
                        mse=sum(float(r[m]) for r in sel)/sum(int(r["origins"]) for r in sel)
                    else:
                        mse=mean(float(r[m])/int(r["origins"]) for r in sel)
                    vals[m]=sqrt(mse)
                items.append(dict(series=panel,movie=movie,fit=fit,support=support,weight=weighting,**vals))
    by_fit=defaultdict(list)
    for row in items:
        by_fit[row["series"],row["fit"],row["support"],row["weight"]].append(row)
    with (output/"recording_sensitivity.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
    checks=defaultdict(list)
    with (output/"frame_sensitivity.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["series","fit","support","weight","omitted_movie","films","ridge_gain_pct","selector_gain_pct"])
        for (panel,fit,support,weight),films in sorted(by_fit.items()):
            for omitted in ("none", *(r["movie"] for r in films)):
                retained=[r for r in films if r["movie"]!=omitted]
                scores=[mean(r[m] for r in retained) for m in methods]
                gains=[100*(1-v/scores[0]) for v in scores[1:]]
                writer.writerow([panel,fit,support,weight,omitted,len(retained),*gains])
                if omitted=="none":
                    checks[(panel,support,weight)].append(gains)
    anchors={
        ("original","all_available","origin"):(.117362700375,.625235476107),
        ("original","all_available","frame"):(.115399170019,.616858047348),
        ("original","18_24","origin"):(-1.484565398134,-.531217822992),
        ("original","18_24","frame"):(-1.480840873089,-.534599926951),
        ("additional","18_24","frame"):(-1.404612490066,-.376963632224)
    }
    for k,(lo,hi) in anchors.items():
        vals=[v[0] for v in checks[k]]
        assert len(vals)==6 and abs(min(vals)-lo)<1e-8 and abs(max(vals)-hi)<1e-8
    report={"n_identical_fits":6,"n_recordings":8,"n_recording_fit_scenarios":len(by_recording),
            "n_frame_sse_input_rows":sum(map(len,by_recording.values())),
            "full_panel_ridge_ranges_checked":len(anchors),"sse_sha256":hashlib.sha256(inputs.read_bytes()).hexdigest()}
    (output/'frame_replay_checks.json').write_text(json.dumps(report,indent=2)+'\n')



if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="Directory for regenerated output tables")
    args=parser.parse_args()
    main(args.output)
