"""Prepare the manuscript table from source-specific score tables without pooling studies."""
from pathlib import Path
import argparse
import pandas as pd

def summarize(root, studies):
    rows = []
    for study, folder in studies:
        scores = root / folder
        groups = pd.read_csv(scores / "groups.csv")
        points = pd.read_csv(scores / "points.csv").query("scope == 'primary'")
        bank = pd.read_csv(scores / "bank_recordings.csv")
        for row in pd.read_csv(scores / "conditions.csv").to_dict("records"):
            condition = row["condition"]
            pts = points[points.condition == condition]
            sub = groups[groups.condition == condition]
            clouds = bank[bank.condition == condition]
            rows.append(dict(study=study, **row,
                point_groups_favoring_simple=int((sub.three_bin_vs_shrink_pct > 0).sum()),
                point_records_favoring_simple=int((pts.three_bin_vs_shrink_pct > 0).sum()),
                records_with_positive_oracle_denominator=int((clouds.oracle_denominator > 0).sum()),
                group_oracle_retention_min=sub.oracle_gain_retained_pct.min(),
                group_oracle_retention_max=sub.oracle_gain_retained_pct.max(),
                corrected_center_groups_favoring_direction=int((sub.corrected_direction_gain_pct > 0).sum()),
                scalar_center_groups_favoring_direction=int((sub.scalar_direction_gain_pct > 0).sum())))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("studies", nargs="+", help="Each entry is study=relative_score_directory")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    summarize(args.root, [s.split("=",1) for s in args.studies]).to_csv(args.out, index=False)
