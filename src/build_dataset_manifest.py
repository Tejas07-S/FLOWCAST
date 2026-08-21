"""FR-06 -- persist a versioned, analysis-ready dataset.

Builds a deterministic dataset manifest: SHA-256 hashes of every raw source
file and every processed output, plus row/column counts. The "version" is
a hash of the pipeline's own source code + the raw file hashes, not a
timestamp -- so it changes only when the data or the pipeline actually
changes, and the same inputs always produce the same version string.

Run after clean_datasets.py, merge_datasets.py, and features.py.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data/raw"
DATA_PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

PIPELINE_SCRIPTS = ["clean_datasets.py", "merge_datasets.py", "features.py"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run():
    raw_files = {
        "traffic_sensor_log.csv": DATA_RAW / "traffic_sensor_log.csv",
        "weather_observations.csv": DATA_RAW / "weather_observations.csv",
        "calendar_events.csv": DATA_RAW / "calendar_events.csv",
    }
    raw_hashes = {name: sha256_file(path) for name, path in raw_files.items()}

    # Pipeline version: a hash of the actual cleaning/merge/feature source code,
    # so the version string changes if and only if the pipeline logic changes --
    # not on every run, and not based on wall-clock time.
    pipeline_hasher = hashlib.sha256()
    for script in PIPELINE_SCRIPTS:
        pipeline_hasher.update((ROOT / "src" / script).read_bytes())
    pipeline_version = pipeline_hasher.hexdigest()[:16]

    # Dataset version: derived from raw-data hashes + pipeline version, so it
    # is fully reproducible from the source files and code -- never a random
    # or timestamp-based identifier.
    version_hasher = hashlib.sha256()
    for name in sorted(raw_hashes):
        version_hasher.update(raw_hashes[name].encode())
    version_hasher.update(pipeline_version.encode())
    dataset_version = version_hasher.hexdigest()[:16]

    merged_path = DATA_PROCESSED / "flowcast_merged.csv"
    features_path = DATA_PROCESSED / "flowcast_features.csv"
    merged_df = pd.read_csv(merged_path, nrows=0)
    features_df = pd.read_csv(features_path, nrows=0)
    merged_rows = sum(1 for _ in open(merged_path)) - 1
    features_rows = sum(1 for _ in open(features_path)) - 1

    manifest = {
        "dataset_name": "FlowCast Northline Corridor",
        "dataset_version": dataset_version,
        "pipeline_version": pipeline_version,
        "version_derivation": "SHA-256(sorted raw-file hashes + pipeline_version); "
                               "pipeline_version = SHA-256(concatenated source of "
                               f"{', '.join(PIPELINE_SCRIPTS)}). Deterministic: identical "
                               "raw files and identical pipeline code always produce this "
                               "exact version string. Not a timestamp or random ID.",
        "raw_sources": {
            name: {"sha256": h, "size_bytes": raw_files[name].stat().st_size}
            for name, h in raw_hashes.items()
        },
        "processed_outputs": {
            "flowcast_merged.csv": {
                "sha256": sha256_file(merged_path),
                "row_count": merged_rows,
                "column_count": len(merged_df.columns),
            },
            "flowcast_features.csv": {
                "sha256": sha256_file(features_path),
                "row_count": features_rows,
                "column_count": len(features_df.columns),
            },
        },
        "generation_pipeline": PIPELINE_SCRIPTS,
    }

    (REPORTS / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"\nDataset version: {dataset_version}")


if __name__ == "__main__":
    run()
