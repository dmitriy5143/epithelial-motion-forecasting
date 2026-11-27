"""Check the public protocol editions against their historical digest records."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    documents = read_json(ROOT / "protocol_versions.json")["documents"]
    referenced = set()

    def check_entry(path, original_digest):
        rel = path.resolve().relative_to(ROOT).as_posix()
        if rel in documents:
            edition = documents[rel]
            if original_digest != edition["original_sha256"]:
                raise ValueError(f"Original protocol record differs for {rel}")
            expected = edition["public_sha256"]
            referenced.add(rel)
        else:
            expected = original_digest
        if digest(path) != expected:
            raise ValueError(f"File digest differs from the public edition for {rel}")

    field_code = ROOT / "pipeline"
    for rel, checksum in read_json(field_code / "protocol_lock.json")["code_and_model_sha256"].items():
        check_entry(field_code / rel, checksum)
    heinrich = ROOT / "known"
    for rel, checksum in read_json(heinrich / "source_lock.json")["sha256"].items():
        check_entry(heinrich / rel, checksum)
    wolf = ROOT / "wolf"
    checksum, name = (wolf / "protocol.sha256").read_text().split()
    if name != "protocol.md":
        raise ValueError("Unexpected Wolf protocol filename")
    check_entry(wolf / name, checksum)
    if referenced != set(documents):
        raise ValueError("A public protocol edition has no corresponding historical checksum")


if __name__ == "__main__":
    verify()
    print("Verified protocol editions, historical source records, forecast code and fitted parameters.")
