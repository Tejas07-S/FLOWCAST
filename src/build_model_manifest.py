"""NFR Transparency -- 'every prediction is traceable to its inputs and model version'.

Builds models/model_manifest.json: for every model file under models/,
records its SHA-256 hash, a short readable version derived from that hash,
the training script that produced it, and (where available) the metadata
already recorded in that model's model card. This does not retrain or
modify any model -- it only fingerprints what's already on disk.

Run any time after training (or just against the models shipped in this
zip -- no retraining required).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# Maps each production/candidate model file to the script that trains it and
# (if one exists) the model card that documents it in more depth.
MODEL_REGISTRY = {
    "volume_random_forest.joblib": {"task": "traffic_volume", "training_script": "train_baselines.py",
                                     "role": "production", "model_card": None},
    "volume_decision_tree.joblib": {"task": "traffic_volume", "training_script": "train_baselines.py",
                                     "role": "candidate (not selected)", "model_card": None},
    "volume_linear_regression.joblib": {"task": "traffic_volume", "training_script": "train_baselines.py",
                                         "role": "candidate (not selected)", "model_card": None},
    "volume_numpy_gradient_descent.joblib": {"task": "traffic_volume", "training_script": "train_baselines.py",
                                              "role": "candidate (not selected)", "model_card": None},
    "svr_volume.joblib": {"task": "traffic_volume", "training_script": "train_advanced.py",
                           "role": "candidate (not selected)", "model_card": None},
    "xgb_volume.joblib": {"task": "traffic_volume", "training_script": "train_advanced.py",
                           "role": "candidate (not selected -- close but not better than RF)", "model_card": None},
    "congestion_hgb_final.joblib": {"task": "congestion", "training_script": "train_improved.py",
                                     "role": "production", "model_card": "congestion_hgb_final_model_card.json"},
    "congestion_random_forest.joblib": {"task": "congestion", "training_script": "train_baselines.py",
                                         "role": "candidate (superseded by Step 11 model)", "model_card": None},
    "congestion_decision_tree.joblib": {"task": "congestion", "training_script": "train_baselines.py",
                                         "role": "candidate (not selected)", "model_card": None},
    "svc_congestion.joblib": {"task": "congestion", "training_script": "train_advanced.py",
                               "role": "candidate (not selected)", "model_card": None},
    "xgb_congestion.joblib": {"task": "congestion", "training_script": "train_advanced.py",
                               "role": "candidate (not selected -- worse than production)", "model_card": None},
    "risk_logreg_final.joblib": {"task": "accident_risk", "training_script": "train_improved.py",
                                  "role": "production", "model_card": "risk_logreg_final_model_card.json"},
    "risk_random_forest.joblib": {"task": "accident_risk", "training_script": "train_baselines.py",
                                   "role": "candidate (superseded by Step 11 model)", "model_card": None},
    "risk_decision_tree.joblib": {"task": "accident_risk", "training_script": "train_baselines.py",
                                   "role": "candidate (not selected)", "model_card": None},
    "svc_risk.joblib": {"task": "accident_risk", "training_script": "train_advanced.py",
                         "role": "candidate (not selected)", "model_card": None},
    "xgb_risk.joblib": {"task": "accident_risk", "training_script": "train_advanced.py",
                         "role": "candidate (not selected -- worse than production)", "model_card": None},
    "travel_time_model.joblib": {"task": "travel_time", "training_script": "train_travel_time.py",
                                  "role": "production", "model_card": "travel_time_model_card.json"},
}

SCALER_FILES = ["baseline_scaler.joblib", "advanced_scaler.joblib", "svr_scaler.joblib", "svc_scaler.joblib",
                 "risk_svc_scaler.joblib", "travel_time_scaler.joblib", "xgb_congestion_label_encoder.joblib"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run():
    manifest = {"models": {}, "supporting_artifacts": {}}

    for filename, info in MODEL_REGISTRY.items():
        path = MODELS / filename
        if not path.exists():
            continue
        full_hash = sha256_file(path)
        entry = {
            "task": info["task"],
            "artifact_filename": filename,
            "sha256": full_hash,
            "version": full_hash[:12],  # short, readable identifier for the UI
            "training_script": f"src/{info['training_script']}",
            "role": info["role"],
        }
        card_name = info["model_card"]
        if card_name and (MODELS / card_name).exists():
            card = json.loads((MODELS / card_name).read_text())
            entry["model_card"] = f"models/{card_name}"
            entry["training_window"] = card.get("training_window")
            entry["test_metrics"] = card.get("test_metrics")
        manifest["models"][filename] = entry

    for filename in SCALER_FILES:
        path = MODELS / filename
        if path.exists():
            manifest["supporting_artifacts"][filename] = {"sha256": sha256_file(path)}

    # GRU is stored as .npz, not .joblib -- fingerprint it too.
    gru_path = MODELS / "gru_numpy_volume.npz"
    if gru_path.exists():
        manifest["models"]["gru_numpy_volume.npz"] = {
            "task": "traffic_volume", "artifact_filename": "gru_numpy_volume.npz",
            "sha256": sha256_file(gru_path), "version": sha256_file(gru_path)[:12],
            "training_script": "src/train_gru_numpy.py", "role": "candidate (not selected -- worse RMSE than RF)",
        }

    (MODELS / "model_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"Fingerprinted {len(manifest['models'])} models and {len(manifest['supporting_artifacts'])} scalers/encoders.")
    for name, entry in manifest["models"].items():
        if entry["role"] == "production":
            print(f"  PRODUCTION: {name} -> version {entry['version']} ({entry['task']})")


if __name__ == "__main__":
    run()
