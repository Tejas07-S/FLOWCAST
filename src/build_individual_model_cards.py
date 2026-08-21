"""Deliverable 7 -- 'model cards recording training window, features,
hyperparameters and test metrics for every model'.

Production models already have individual cards (congestion_hgb_final_model_card.json,
risk_logreg_final_model_card.json, travel_time_model_card.json). This script
adds individual cards for the remaining candidate models -- Linear
Regression, Decision Tree, Random Forest, SVM, XGBoost, NumPy Gradient
Descent, NumPy GRU -- using ONLY numbers already recorded in
reports/*_validation_scoreboard.csv, models/*_model_card.json (the combined
cards), and the hyperparameters as literally written in the training
scripts. Nothing here is retrained or newly measured.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def load_csv_rows(path, task_filter=None, model_filter=None):
    df = pd.read_csv(path)
    if task_filter:
        df = df[df.task.astype(str).str.contains(task_filter, case=False, na=False)] if "task" in df.columns else df
    if model_filter:
        df = df[df.model.astype(str).str.contains(model_filter, case=False, na=False)]
    return df


def run():
    baseline_scores = pd.read_csv(REPORTS / "baseline_validation_scoreboard.csv")
    advanced_scores = pd.read_csv(REPORTS / "advanced_validation_scoreboard.csv")
    baseline_card = json.loads((MODELS / "baseline_model_card.json").read_text())
    advanced_card = json.loads((MODELS / "advanced_model_card.json").read_text())
    gru_card = json.loads((MODELS / "gru_model_card.json").read_text()) if (MODELS / "gru_model_card.json").exists() else {}
    final_eval = json.loads((MODELS / "final_evaluation.json").read_text())

    shared_baseline_meta = {
        "training_window": {"train_end": baseline_card["train_end"], "validation_end": baseline_card["validation_end"]},
        "split": baseline_card["split"],
        "feature_set_file": "models/feature_list.txt",
        "feature_count": baseline_card["feature_count"],
    }
    shared_advanced_meta = {
        "training_window": {"train_end": advanced_card["train_end"], "validation_end": advanced_card["validation_end"]},
        "split": advanced_card["split"],
        "feature_set_file": "models/feature_list.txt",
    }

    cards = {}

    # ---------------- Volume (regression) candidates ----------------
    vol_val = baseline_scores[baseline_scores.task == "volume_validation"].set_index("model")
    cards["volume_linear_regression"] = {
        "model_name": "Linear Regression", "task": "traffic_volume", "artifact": "models/volume_linear_regression.joblib",
        **shared_baseline_meta,
        "hyperparameters": {"note": "ordinary least squares (scikit-learn LinearRegression), no tunable hyperparameters"},
        "validation_metrics": vol_val.loc["linear_regression"][["MAE", "RMSE", "MAPE", "R2"]].to_dict(),
        "test_metrics": None,
        "status": "candidate, not selected -- Random Forest had lower validation RMSE",
        "limitations": "Assumes a linear relationship between features and volume; underfits relative to tree-based models on this data.",
    }
    cards["volume_decision_tree"] = {
        "model_name": "Decision Tree", "task": "traffic_volume", "artifact": "models/volume_decision_tree.joblib",
        **shared_baseline_meta,
        "hyperparameters": {"max_depth": 16, "min_samples_leaf": 8, "random_state": 42},
        "validation_metrics": vol_val.loc["decision_tree"][["MAE", "RMSE", "MAPE", "R2"]].to_dict(),
        "test_metrics": None,
        "status": "candidate, not selected -- Random Forest (an ensemble of trees) generalizes better",
        "limitations": "Single tree; higher variance than the Random Forest ensemble.",
    }
    cards["volume_random_forest_candidate_summary"] = {
        "model_name": "Random Forest", "task": "traffic_volume", "artifact": "models/volume_random_forest.joblib",
        **shared_baseline_meta,
        "hyperparameters": {"n_estimators": 20, "max_depth": 16, "min_samples_leaf": 5, "random_state": 42},
        "validation_metrics": vol_val.loc["random_forest"][["MAE", "RMSE", "MAPE", "R2"]].to_dict(),
        "test_metrics": final_eval["volume"][0],
        "status": "SELECTED -- production model for traffic volume",
        "limitations": "See reports/FlowCast_Step11_Requirements_Gap_Analysis.docx for the full limitation analysis "
                        "of the congestion/risk targets that depend indirectly on volume quality.",
    }
    cards["volume_numpy_gradient_descent"] = {
        "model_name": "NumPy Gradient Descent (Linear Regression from scratch)", "task": "traffic_volume",
        "artifact": "models/volume_numpy_gradient_descent.joblib",
        **shared_baseline_meta,
        "hyperparameters": {"learning_rate": 0.03, "iterations": 250, "implementation": "src/numpy_gradient_descent.py"},
        "validation_metrics": vol_val.loc["numpy_gradient_descent"][["MAE", "RMSE", "MAPE", "R2"]].to_dict(),
        "test_metrics": None,
        "status": "candidate, not selected -- included to demonstrate the underlying optimisation mathematics "
                  "(explicit batch gradient descent) rather than to compete on accuracy",
        "limitations": "Same linear-model ceiling as scikit-learn's LinearRegression; slightly worse fit due to "
                        "finite iteration count rather than a closed-form solution.",
    }
    xgb_vol = advanced_scores[(advanced_scores.task == "volume") & (advanced_scores.model == "XGBoost")]
    cards["volume_xgboost"] = {
        "model_name": "XGBoost", "task": "traffic_volume", "artifact": "models/xgb_volume.joblib",
        **shared_advanced_meta,
        "hyperparameters": {"n_estimators": 300, "max_depth": "tuned via 3-fold time-series CV (6 or 8)",
                              "learning_rate": "tuned via 3-fold time-series CV (0.08 or 0.06)",
                              "subsample": 0.9, "colsample_bytree": 0.9, "random_state": 42,
                              "tuning_record": "reports/xgboost_time_cv.csv"},
        "validation_metrics": xgb_vol[["MAPE", "RMSE"]].to_dict("records")[0] if len(xgb_vol) else None,
        "test_metrics": None,
        "status": "candidate, not selected -- close to Random Forest on validation RMSE (59.8 vs ~60.9) but not "
                  "enough of a margin to justify replacing the already-selected production model",
        "limitations": "Not evaluated on the held-out test window since it was not selected in validation.",
    }
    svr_vol = advanced_scores[(advanced_scores.task == "volume") & (advanced_scores.model.str.contains("SVR", na=False))]
    cards["volume_svr"] = {
        "model_name": "SVR (RBF kernel)", "task": "traffic_volume", "artifact": "models/svr_volume.joblib",
        **shared_advanced_meta,
        "hyperparameters": {"C": 20, "epsilon": 0.08, "gamma": "scale", "kernel": "rbf",
                              "training_sample_size": advanced_card["svm_training_rows"]["volume"]},
        "validation_metrics": svr_vol[["MAPE", "RMSE"]].to_dict("records")[0] if len(svr_vol) else None,
        "test_metrics": None,
        "status": "candidate, not selected -- weakest regression candidate on validation",
        "limitations": "Trained on a 5,000-row time-ordered sample (kernel SVR does not scale to the full "
                        "126k-row training set on this hardware), so it sees less data than the tree-based models.",
    }

    # ---------------- Congestion (classification) candidates ----------------
    con_val = baseline_scores[baseline_scores.task == "congestion_validation"].set_index("model")
    cards["congestion_decision_tree"] = {
        "model_name": "Decision Tree", "task": "congestion", "artifact": "models/congestion_decision_tree.joblib",
        **shared_baseline_meta,
        "hyperparameters": {"max_depth": 18, "min_samples_leaf": 8, "class_weight": "balanced", "random_state": 42},
        "validation_metrics": con_val.loc["decision_tree"][["Accuracy", "Macro-F1"]].to_dict(),
        "test_metrics": None, "status": "candidate, not selected",
        "limitations": "Single tree; more prone to overfitting the majority Free-flow class than the ensemble.",
    }
    cards["congestion_random_forest_step10"] = {
        "model_name": "Random Forest (Step 10)", "task": "congestion", "artifact": "models/congestion_random_forest.joblib",
        **shared_baseline_meta,
        "hyperparameters": {"n_estimators": 20, "max_depth": 18, "min_samples_leaf": 5,
                              "class_weight": "balanced_subsample", "random_state": 42},
        "validation_metrics": con_val.loc["random_forest"][["Accuracy", "Macro-F1"]].to_dict(),
        "test_metrics": {"Macro-F1": final_eval["congestion"]["Macro-F1"], "Accuracy": final_eval["congestion"]["Accuracy"]},
        "status": "superseded by Step 11 production model (HistGradientBoosting) -- Macro-F1 0.754 vs 0.769",
        "limitations": "Missed the 0.80 Macro-F1 target; confuses adjacent classes (Heavy/Severe) most.",
    }
    xgb_con = advanced_scores[(advanced_scores.task == "congestion") & (advanced_scores.model == "XGBoost")]
    cards["congestion_xgboost"] = {
        "model_name": "XGBoost", "task": "congestion", "artifact": "models/xgb_congestion.joblib",
        **shared_advanced_meta,
        "hyperparameters": {"n_estimators": 260, "max_depth": 8, "learning_rate": 0.07, "subsample": 0.9,
                              "colsample_bytree": 0.9, "random_state": 42, "objective": "multi:softprob",
                              "label_encoding": "models/xgb_congestion_label_encoder.joblib (required by current xgboost; see reports/step12_must_priority_implementation.md)"},
        "validation_metrics": xgb_con[["Macro-F1"]].to_dict("records")[0] if len(xgb_con) else None,
        "test_metrics": None,
        "status": "candidate, not selected -- worse than the production HistGradientBoosting model (0.749 vs 0.769 val)",
        "limitations": "Not evaluated on the held-out test window since it was not selected in validation.",
    }
    svc_con = advanced_scores[(advanced_scores.task == "congestion") & (advanced_scores.model.str.contains("SVC", na=False))]
    cards["congestion_svm"] = {
        "model_name": "SVC (RBF kernel)", "task": "congestion", "artifact": "models/svc_congestion.joblib",
        **shared_advanced_meta,
        "hyperparameters": {"C": 12, "gamma": "scale", "kernel": "rbf", "class_weight": "balanced",
                              "training_sample_size": advanced_card["svm_training_rows"]["congestion"]},
        "validation_metrics": svc_con[["Macro-F1"]].to_dict("records")[0] if len(svc_con) else None,
        "test_metrics": None, "status": "candidate, not selected",
        "limitations": "Trained on a 5,000-row sample; weakest classification candidate on validation (Macro-F1 ~0.69).",
    }

    # ---------------- Accident risk (classification) candidates ----------------
    risk_val = baseline_scores[baseline_scores.task == "risk_validation"].set_index("model")
    cards["risk_decision_tree"] = {
        "model_name": "Decision Tree", "task": "accident_risk", "artifact": "models/risk_decision_tree.joblib",
        **shared_baseline_meta,
        "hyperparameters": {"max_depth": 18, "min_samples_leaf": 8, "class_weight": "balanced", "random_state": 42},
        "validation_metrics": risk_val.loc["decision_tree"][["ROC-AUC", "F1"]].to_dict(),
        "test_metrics": None, "status": "candidate, not selected -- near-random on this rare-event target",
        "limitations": "See reports/FlowCast_Step11_Requirements_Gap_Analysis.docx for the full accident-risk data-ceiling discussion.",
    }
    cards["risk_random_forest_step10"] = {
        "model_name": "Random Forest (Step 10)", "task": "accident_risk", "artifact": "models/risk_random_forest.joblib",
        **shared_baseline_meta,
        "hyperparameters": {"n_estimators": 20, "max_depth": 18, "min_samples_leaf": 5,
                              "class_weight": "balanced_subsample", "random_state": 42},
        "validation_metrics": risk_val.loc["random_forest"][["ROC-AUC", "F1"]].to_dict(),
        "test_metrics": final_eval["accident_risk"],
        "status": "superseded by Step 11 production model (Logistic Regression) -- ROC-AUC 0.507 vs 0.627",
        "limitations": "46 mostly-irrelevant features against a <1% positive class caused this model to fit noise; "
                        "diagnosed and fixed in Step 11 (see reports/step11_project_fix_report.md).",
    }
    xgb_risk = advanced_scores[(advanced_scores.task == "accident risk") & (advanced_scores.model == "XGBoost")]
    cards["risk_xgboost"] = {
        "model_name": "XGBoost", "task": "accident_risk", "artifact": "models/xgb_risk.joblib",
        **shared_advanced_meta,
        "hyperparameters": {"n_estimators": 260, "max_depth": 6, "learning_rate": 0.06, "subsample": 0.9,
                              "colsample_bytree": 0.9, "random_state": 42, "scale_pos_weight": "class-imbalance ratio", "eval_metric": "auc"},
        "validation_metrics": xgb_risk[["ROC-AUC"]].to_dict("records")[0] if len(xgb_risk) else None,
        "test_metrics": None,
        "status": "candidate, not selected -- worse than the production Logistic Regression model (0.540 vs 0.627 val)",
        "limitations": "Not evaluated on the held-out test window since it was not selected in validation.",
    }
    svc_risk = advanced_scores[(advanced_scores.task == "accident risk") & (advanced_scores.model.str.contains("SVC", na=False))]
    cards["risk_svm"] = {
        "model_name": "SVC (RBF kernel)", "task": "accident_risk", "artifact": "models/svc_risk.joblib",
        **shared_advanced_meta,
        "hyperparameters": {"C": 8, "gamma": "scale", "kernel": "rbf", "class_weight": "balanced",
                              "training_sample_size": advanced_card["svm_training_rows"]["risk"]},
        "validation_metrics": svc_risk[["ROC-AUC"]].to_dict("records")[0] if len(svc_risk) else None,
        "test_metrics": None, "status": "candidate, not selected -- near-random",
        "limitations": "Same rare-event data-ceiling issue as every other risk candidate; see the Step 11 report.",
    }

    # ---------------- Deep learning ----------------
    cards["volume_gru"] = {
        "model_name": "NumPy GRU (from scratch)", "task": "traffic_volume", "artifact": "models/gru_numpy_volume.npz",
        "training_script": "src/train_gru_numpy.py",
        "implementation": "Hand-implemented GRU gates and backpropagation-through-time in raw NumPy -- no PyTorch/TensorFlow, no pretrained weights.",
        "hyperparameters": gru_card if gru_card else {"note": "see models/gru_model_card.json / reports/gru_results.md"},
        "test_metrics": final_eval["volume"][1],
        "status": "NOT MET -- RMSE 66.13 vs Random Forest's 61.51; GRU does not beat the classical model on this data",
        "limitations": "Sequence models typically need more data/longer training to beat well-tuned tree "
                        "ensembles on tabular-style traffic features; see reports/gru_results.md for training curves.",
    }

    for name, card in cards.items():
        (MODELS / f"model_card_{name}.json").write_text(json.dumps(card, indent=2, default=str))

    print(f"Wrote {len(cards)} individual model cards to models/model_card_*.json")
    for name in cards:
        print(f"  - models/model_card_{name}.json")


if __name__ == "__main__":
    run()
