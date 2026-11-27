"""Build the two frozen midpoint crops and run the registered image measurement."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
from measure import extract

files = json.loads((HERE / "deposit.json").read_text())["files"]
rows = []
for condition in ("control", "stimulated"):
    item, = [f for f in files if f["key"].lower().startswith(condition + " tissue phase")]
    path = HERE / "raw" / item["key"]
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == item["checksum"].split(":")[1]
    with tifffile.TiffFile(path) as tf:
        a = tf.pages[0]
        assert a.tags["XResolution"].value == a.tags["YResolution"].value == (764525, 1000000)
        assert "frames=61" in a.description and r"unit=\u00B5m" in a.description
    full = tifffile.memmap(path, mode="r")
    assert full.ndim == 3 and full.shape[0] == 61
    y, x = [(v-1024)//2 for v in full.shape[1:]]
    region = full[:, y:y+1024, x:x+1024]
    key = "WOLF_" + condition
    ids = [f"{item['key']}#{i}" for i in range(len(region))]
    fields, receipt = extract(region, np.arange(61)*10, 1000000/764525, key, ids)
    directory = HERE / "fields"
    directory.mkdir(exist_ok=True)
    dst = directory / (key+".npz")
    np.savez_compressed(dst, **fields)
    receipt.update(source_md5=item["checksum"], file=item["key"], native_full_shape=list(full.shape),
                   roi_xywh=[x,y,1024,1024], sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
    (directory / (key+".json")).write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    rows.append(dict(recording=key, path="fields/"+dst.name, condition="Wolf_"+condition, acquisition_date="undocumented",
                     culture_id="undocumented", analysis_group=key, measurement="phase_NCC_central_native"))
    print(key, receipt["grid_shape"], receipt["all_shift_checks_passed"], flush=True)
with (HERE / "roster.csv").open("w", newline="") as f:
    w=csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
