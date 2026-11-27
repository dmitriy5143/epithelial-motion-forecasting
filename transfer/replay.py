"""Restore only the selected published fields and verify a complete replay against the reference."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(index, cohort, archives):
    for archive, sha in index["archives"].items():
        if archive.startswith(cohort + "-") and digest(archives / archive) != sha:
            raise ValueError(f"Field archive failed integrity verification: {archive}")
    for entry in index["fields"][cohort]:
        target = ROOT / entry["path"]
        if target.is_file():
            if digest(target) != entry["sha256"]:
                raise ValueError(f"Existing field differs from published value: {entry['path']}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as out:
            tmp = Path(out.name)
            try:
                for archive, member in entry["pieces"]:
                    with ZipFile(archives / archive) as z, z.open(member) as src:
                        shutil.copyfileobj(src, out)
                out.close()
                if tmp.stat().st_size != entry["bytes"] or digest(tmp) != entry["sha256"]:
                    raise ValueError(f"Restored field differs from reference: {entry['path']}")
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)


def check_csv(expected, actual):
    with expected.open(newline="") as left, actual.open(newline="") as right:
        a, b = csv.reader(left), csv.reader(right)
        if next(a) != next(b):
            raise ValueError(f"Header differs in {expected.name}")
        for i, (r, s) in enumerate(zip(a, b, strict=True), start=2):
            for x, y in zip(r, s, strict=True):
                if x == y:
                    continue
                # Integer counts, IDs, flags and all categorical labels match as strings.
                if x.isdecimal() or x in ("", "True", "False"):
                    raise ValueError(f"{expected.name}, row {i}: {x!r} vs {y!r}")
                try:
                    matches = math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-12)
                except ValueError:
                    matches = False
                if not matches:
                    raise ValueError(f"{expected.name}, row {i}: {x!r} vs {y!r}")


def score_one(task):
    import numpy as np
    sys.path.insert(0, str(ROOT / "pipeline"))
    import score
    row, folder = task
    name = row["recording"]
    row["path"] = Path(folder) / row["path"]
    inputs = ROOT / "pipeline/inputs"
    model = json.loads((inputs / "scalar.json").read_text())
    controls = json.loads((inputs / "controls.json").read_text())
    with np.load(inputs / "donors.npz", allow_pickle=False) as z:
        pools = [score.zvec(z[f"bin{i}"]) for i in range(3)]
    return name, score.score_record(row, model, controls, pools)


def calculate(roster, out, jobs):
    sys.path.insert(0, str(ROOT / "pipeline"))
    import score
    if jobs == 1:
        score.main(roster, out)
        return
    with roster.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=min(jobs, len(rows))) as pool:
        outputs = dict(pool.map(score_one, [(row, roster.parent) for row in rows]))
    # Retain the canonical roster checks, source hashing, CSV order and aggregation.
    original = score.score_record
    score.score_record = lambda row, *_: outputs.pop(row["recording"])
    try:
        score.main(roster, out)
        if outputs:
            raise ValueError("Some parallel records were not used in the serialized roster")
    finally:
        score.score_record = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("wolf", "heinrich", "known", "all"))
    parser.add_argument("--archives", type=Path, default=None, help="Directory containing the field ZIPs. Omit if the checksum-matched NPZs are already in place.")
    parser.add_argument("--out", required=True, type=Path, help="New directory for computed CSVs")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel records (default 4). Use 1 for the serial reference implementation.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    from verify_protocols import verify
    verify()
    idx = json.loads((ROOT / "index.json").read_text())
    for rel, sha in idx["core_sha256"].items():
        if digest(ROOT / rel) != sha:
            raise ValueError(f"Core file failed checksum: {rel}")
    names = list(idx["fields"]) if args.cohort == "all" else ["known" if args.cohort == "heinrich" else args.cohort]
    if args.out.exists():
        raise FileExistsError(args.out)
    for name in names:
        if name not in idx["fields"]:
            raise ValueError(f"No released score for {name}. See cohort disposition in index.json.")
        if args.archives is not None:
            restore(idx, name, args.archives)
        for field in idx["fields"][name]:
            if digest(ROOT / field["path"]) != field["sha256"]:
                raise ValueError(f"Field digest mismatch: {field['path']}")
        out = args.out / name
        calculate(ROOT / name / "roster.csv", out, args.jobs)
        reference = ROOT / idx["reference"][name]
        for expected in sorted(reference.glob("*.csv")):
            check_csv(expected, out / expected.name)
        if json.loads((reference / "inputs.json").read_text()) != json.loads((out / "inputs.json").read_text()):
            raise ValueError(f"{name}: the recomputed roster, input fields or model parameters differ.")
        print(f"{name}: reproduced all seven CSV tables and the input manifest.", flush=True)
        if name == "known" and (ROOT / name / "sensitivity.py").exists():
            work = args.out / "heinrich_sensitivity"
            work.mkdir()
            shutil.copyfile(ROOT / name / "sensitivity.py", work / "sensitivity.py")
            shutil.copyfile(ROOT / name / "roster.csv", work / "roster.csv")
            (work / "results").mkdir()
            for filename in ("points.csv", "bank_recordings.csv"):
                shutil.copyfile(out / filename, work / "results" / filename)
            subprocess.run([sys.executable, "-B", str(work / "sensitivity.py")], check=True, stdout=subprocess.DEVNULL)
            for filename in ("middle_density_groups.csv","middle_density_sizes.csv","uncapped_sensitivity.csv"):
                check_csv(ROOT / name / filename, work / filename)
            print("Heinrich: reproduced all three sensitivity tables.", flush=True)


    if args.cohort == "all":
        from combine import summarize
        with (ROOT / "manuscript_table.csv").open(newline="") as f:
            labels = list(dict.fromkeys(row["study"] for row in csv.DictReader(f)))
        cohort_by_study = {"Wolf":"wolf", "Heinrich":"known"}
        studies = [(study, cohort_by_study[study]) for study in labels]
        if {name for study,name in studies} != set(names):
            raise ValueError("Combined table and released cohort names disagree")
        combined = args.out / "manuscript_table.csv"
        summarize(args.out, studies).to_csv(combined, index=False)
        check_csv(ROOT / "manuscript_table.csv", combined)
        print("Reproduced the combined manuscript table.", flush=True)


if __name__ == "__main__":
    main()
