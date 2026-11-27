"""Recompute DCIS comparisons conditional on earlier use of the same field."""
import csv
from math import sqrt, isclose
from pathlib import Path
from statistics import mean
import sys

SOURCE=Path(__file__).with_name("fields.csv")
names=["source_proposal","validation_chosen_continuous","validation_chosen_selector"]
def main(out):
    with SOURCE.open(newline="") as f:
        fields=list(csv.DictReader(f))
    assert len(fields)==len({r["recording"] for r in fields})==78
    groups={"R2_all":[r for r in fields if r["repeat"]=="R2"],
            "R2_previously_scored":[r for r in fields if r["repeat"]=="R2" and r["previously_scored"]=="1"],
            "R2_remaining":[r for r in fields if r["repeat"]=="R2" and r["previously_scored"]=="0"],
            "R3_all":[r for r in fields if r["repeat"]=="R3"]}
    summary=[]
    for label,count in zip(groups,(39,12,27,39)):
        records=groups[label]
        conditions=sorted({r["condition"] for r in records})
        assert len(records)==count and len(conditions)==4
        scores={n:sqrt(mean(mean(float(r[n]) for r in records if r["condition"]==c) for c in conditions)) for n in names}
        base,continuous,selected=(scores[n] for n in names)
        summary.append(dict(subset=label,fields=count,conditions=len(conditions),**scores,
                            continuous_gain_pct=100*(1-continuous/base),
                            candidate_over_continuous_gain_pct=100*(1-selected/continuous)))
    assert isclose(summary[0]['continuous_gain_pct'],24.41208289,abs_tol=1e-8)
    assert isclose(summary[-1]['continuous_gain_pct'],11.09725906,abs_tol=1e-8)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"by_subset.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
if __name__=="__main__":
    main(Path(sys.argv[1]))
