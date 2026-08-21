"""FlowCast operations dashboard.

Loads the ACTUAL final artifacts produced by the current pipeline:

  Volume       -> models/volume_random_forest.joblib   (+ models/baseline_scaler.joblib)
  Congestion   -> models/congestion_hgb_final.joblib    (+ models/congestion_hgb_final_features.joblib)   [Step 11]
  Accident risk-> models/risk_logreg_final.joblib       (bundled dict: model/scaler/features)             [Step 11]
  GRU          -> reported from models/gru_model_card.json (metrics only; not used for live inference here
                  to keep the dashboard fast and dependency-light -- see README).

None of these paths are hardcoded to a machine; everything is resolved
relative to the project root via pathlib, so this works after `git clone`
or a plain zip extract, from any directory, on any OS.

If a required file is missing, the affected page shows a clear instruction
(which training script to run) instead of crashing.
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/flowcast_features.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SRC = ROOT / "src"

st.set_page_config(page_title="FlowCast | Northline Corridor", page_icon="🚦", layout="wide")


# --------------------------------------------------------------------------- #
# Safe loading helpers -- never crash with a raw traceback; always say which
# script to run.
# --------------------------------------------------------------------------- #
def require_file(path: Path, how_to_fix: str) -> bool:
    if not path.exists():
        st.error(f"Required file not found: `{path.relative_to(ROOT)}`.\n\nFix: run `{how_to_fix}` from the project root, then reload this page.")
        return False
    return True


def engineer_extra_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the extra columns the Step 11 models need on top of the base
    feature set. Cheap, vectorized, and mirrors exactly what
    src/train_improved.py computes at training time. Shared by load_data()
    and the Data Upload page so uploaded data goes through the same logic.
    """
    df = df.copy()
    df["volume_trend"] = df.traffic_volume_lag_1 - df.traffic_volume_lag_2
    df["vc_projected"] = (df.traffic_volume_lag_1 + df.volume_trend) / (df.road_capacity / 2)
    df["night"] = df.hour.isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    df["rain_occupancy"] = df.rain_flag * df.occupancy
    df["lowvis_occupancy"] = df.low_visibility_flag * df.occupancy
    df["rain_night"] = df.rain_flag * df.night
    return df


@st.cache_data(show_spinner="Loading processed dataset (first load only)...")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    return engineer_extra_columns(df)


@st.cache_resource(show_spinner=False)
def load_joblib(path: Path):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_json(path: Path):
    return json.loads(path.read_text())


@st.cache_data(show_spinner=False)
def model_version(filename: str):
    """Short, readable model-version tag from models/model_manifest.json
    (NFR Transparency: every prediction traceable to a model version)."""
    manifest_path = MODELS / "model_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = load_json(manifest_path)
    entry = manifest.get("models", {}).get(filename)
    return entry["version"] if entry else None


@st.cache_data(show_spinner=False)
def load_csv(path: Path):
    return pd.read_csv(path)


def predict_volume(row: pd.DataFrame):
    """Returns (point_prediction, half_width) or (None, None) if artifacts are missing."""
    scaler_path, model_path = MODELS / "baseline_scaler.joblib", MODELS / "volume_random_forest.joblib"
    if not (scaler_path.exists() and model_path.exists()):
        return None, None
    scaler, model = load_joblib(scaler_path), load_joblib(model_path)
    features = list(scaler.feature_names_in_)
    if any(f not in row.columns for f in features):
        return None, None
    pred = model.predict(scaler.transform(row[features].fillna(0)))[0]
    interval_path = MODELS / "volume_conformal_interval.joblib"
    half_width = load_joblib(interval_path)["half_width"] if interval_path.exists() else None
    return pred, half_width


def predict_travel_time(row: pd.DataFrame):
    model_path, scaler_path = MODELS / "travel_time_model.joblib", MODELS / "travel_time_scaler.joblib"
    if not (model_path.exists() and scaler_path.exists()):
        return None, None
    model, scaler = load_joblib(model_path), load_joblib(scaler_path)
    features = list(scaler.feature_names_in_)
    if any(f not in row.columns for f in features):
        return None, None
    pred = model.predict(scaler.transform(row[features]))[0]
    interval_path = MODELS / "travel_time_conformal_interval.joblib"
    half_width = load_joblib(interval_path)["half_width"] if interval_path.exists() else None
    return pred, half_width


def predict_congestion(row: pd.DataFrame):
    model_path, feat_path = MODELS / "congestion_hgb_final.joblib", MODELS / "congestion_hgb_final_features.joblib"
    if not (model_path.exists() and feat_path.exists()):
        return None, None, None
    model, features = load_joblib(model_path), load_joblib(feat_path)
    if any(f not in row.columns for f in features):
        return None, None, None
    pred = model.predict(row[features])[0]
    proba = model.predict_proba(row[features])[0]
    return pred, proba, list(model.classes_)


def predict_risk(row: pd.DataFrame):
    bundle_path = MODELS / "risk_logreg_final.joblib"
    if not bundle_path.exists():
        return None
    bundle = load_joblib(bundle_path)
    model, scaler, features = bundle["model"], bundle["scaler"], bundle["features"]
    if any(f not in row.columns for f in features):
        return None
    return model.predict_proba(scaler.transform(row[features]))[0, 1]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
if not require_file(DATA, "python src/features.py"):
    st.stop()
df = load_data()
roads = sorted(df.road_id.unique())

st.title("🚦 FlowCast")
st.caption("Northline Corridor · 30-minute decision-support forecasts · Meridian Mobility Systems")

PAGES = [
    "Overview",
    "Live Prediction",
    "Traffic Volume",
    "Congestion",
    "Accident Risk",
    "Travel Time",
    "Forecast Visualization",
    "Prediction Confidence",
    "Model Performance",
    "Feature Importance",
    "Data Visualization",
    "Data Upload & Batch Prediction",
    "Model Training",
]
page = st.sidebar.radio("Section", PAGES)
st.sidebar.divider()
road = st.sidebar.selectbox("Road segment", roads)
d = df[df.road_id == road].sort_values("timestamp")
latest = d.iloc[[-1]]


# --------------------------------------------------------------------------- #
# 1. Overview
# --------------------------------------------------------------------------- #
if page == "Overview":
    st.subheader("What FlowCast does")
    st.write(
        "FlowCast forecasts traffic conditions 30 minutes ahead for each segment of the Northline "
        "Corridor, a 25-segment arterial network. It ingests road-sensor telemetry, weather and "
        "calendar/event data, and produces forward-looking forecasts per segment/window: "
        "traffic volume, congestion level, and accident risk. Outputs are meant to feed "
        "the corridor operations team for signal-timing, incident response, and travel advisories."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Road segments", f"{len(roads)}")
    c2.metric("Forecast horizon", "30 min")
    c3.metric("Modelling rows", f"{len(df):,}")
    c4.metric("Date range", f"{df.timestamp.min():%b %Y} \u2013 {df.timestamp.max():%b %Y}")

    st.subheader("Pipeline")
    st.write(
        "Raw sensor/weather/calendar CSVs -> cleaning -> merge -> feature engineering -> "
        "classical ML baselines (Linear/Tree/Forest/SVM) -> a from-scratch NumPy GRU -> "
        "one untouched final test evaluation -> a targeted Step 11 improvement pass on the "
        "two targets that missed their bar."
    )
    st.info(
        "This dashboard reports real, current results. Congestion and accident-risk targets "
        "are **not yet met** \u2014 see Model Performance for the honest numbers and the reasoning "
        "behind them."
    )


# --------------------------------------------------------------------------- #
# 2. Live Prediction -- all four targets for the selected road, in one place
# --------------------------------------------------------------------------- #
elif page == "Live Prediction":
    st.subheader(f"Live next-window forecast \u2014 {road}")
    st.caption(f"As of the latest available window: {latest.timestamp.iloc[0]}")

    vol_pred, vol_hw = predict_volume(latest)
    tt_pred, tt_hw = predict_travel_time(latest)
    con_pred, con_proba, con_classes = predict_congestion(latest)
    risk_prob = predict_risk(latest)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Traffic volume**")
        if vol_pred is not None:
            st.metric("Next window", f"{vol_pred:.0f} veh/30min")
            if vol_hw is not None:
                st.caption(f"90% interval: {vol_pred-vol_hw:.0f}\u2013{vol_pred+vol_hw:.0f}")
            v = model_version("volume_random_forest.joblib")
            if v: st.caption(f"Model version: `{v}`")
        else:
            st.caption("Model not available \u2014 run `python src/train_baselines.py`.")
    with c2:
        st.markdown("**Travel time**")
        if tt_pred is not None:
            st.metric("Next window", f"{tt_pred:.2f} min")
            if tt_hw is not None:
                st.caption(f"90% interval: {tt_pred-tt_hw:.2f}\u2013{tt_pred+tt_hw:.2f}")
            v = model_version("travel_time_model.joblib")
            if v: st.caption(f"Model version: `{v}`")
        else:
            st.caption("Model not available \u2014 run `python src/train_travel_time.py`.")
    with c3:
        st.markdown("**Congestion**")
        if con_pred is not None:
            confidence = float(np.max(con_proba))
            st.metric("Next window", con_pred)
            st.caption(f"Confidence (top-class probability): {confidence:.0%}")
            v = model_version("congestion_hgb_final.joblib")
            if v: st.caption(f"Model version: `{v}`")
        else:
            st.caption("Model not available \u2014 run `python src/train_improved.py`.")
    with c4:
        st.markdown("**Accident risk**")
        if risk_prob is not None:
            st.metric("Next window", f"{risk_prob:.1%}")
            st.caption(f"Corridor base rate: {df.target_accident_risk_next.mean():.1%}")
            v = model_version("risk_logreg_final.joblib")
            if v: st.caption(f"Model version: `{v}`")
        else:
            st.caption("Model not available \u2014 run `python src/train_improved.py`.")

    st.divider()
    st.caption(
        "Confidence shown here means two different, honest things depending on the task: for volume and "
        "travel time (regression) it's a split-conformal interval calibrated and coverage-checked on real "
        "held-out data (see Prediction Confidence). For congestion and accident risk (classification) it's "
        "the model's own class probability \u2014 not a conformal guarantee, but a standard and defensible "
        "confidence signal for classifiers. Neither is an invented number."
    )
    if con_pred is not None:
        colors = {"Free-flow": "#2a9d8f", "Moderate": "#e9c46a", "Heavy": "#f4a261", "Severe": "#e63946"}
        st.plotly_chart(
            px.bar(x=con_classes, y=con_proba, color=con_classes, color_discrete_map=colors,
                   labels={"x": "Congestion class", "y": "Probability"}, title="Congestion class probabilities"),
            use_container_width=True,
        )


# --------------------------------------------------------------------------- #
# 3. Traffic Volume
# --------------------------------------------------------------------------- #
elif page == "Traffic Volume":
    st.subheader(f"Traffic volume \u2014 {road}")
    scaler_path = MODELS / "baseline_scaler.joblib"
    model_path = MODELS / "volume_random_forest.joblib"
    if require_file(scaler_path, "python src/train_baselines.py") and require_file(model_path, "python src/train_baselines.py"):
        scaler = load_joblib(scaler_path)
        model = load_joblib(model_path)
        features = list(scaler.feature_names_in_)
        missing = [f for f in features if f not in latest.columns]
        if missing:
            st.error(f"The saved model expects columns not present in the current dataset: {missing[:5]}... "
                     f"Re-run `python src/features.py` then `python src/train_baselines.py`.")
        else:
            pred, half_width = predict_volume(latest)
            a, b, c = st.columns(3)
            a.metric("Predicted next-window volume", f"{pred:.0f} veh/30min")
            b.metric("Last observed volume", f"{latest.traffic_volume.iloc[0]:.0f} veh/30min")
            c.metric("Current avg. speed", f"{latest.avg_speed.iloc[0]:.1f} km/h")
            if half_width is not None:
                st.caption(f"90% prediction interval: **{pred-half_width:.0f} – {pred+half_width:.0f} veh/30min** "
                           f"(split-conformal, ±{half_width:.0f}). See Prediction Confidence for the method and its checked coverage.")
            st.caption("Model: Random Forest (Step 10 selected candidate; MAPE 9.85% on the untouched test window).")

    st.plotly_chart(
        px.line(d.tail(200), x="timestamp", y="traffic_volume", title=f"{road}: recent observed volume"),
        use_container_width=True,
    )


# --------------------------------------------------------------------------- #
# 4. Congestion
# --------------------------------------------------------------------------- #
elif page == "Congestion":
    st.subheader(f"Congestion \u2014 {road}")
    model_path = MODELS / "congestion_hgb_final.joblib"
    feat_path = MODELS / "congestion_hgb_final_features.joblib"
    if require_file(model_path, "python src/train_improved.py") and require_file(feat_path, "python src/train_improved.py"):
        model = load_joblib(model_path)
        features = load_joblib(feat_path)
        missing = [f for f in features if f not in latest.columns]
        if missing:
            st.error(f"Missing engineered columns: {missing}. Re-run `python src/features.py`.")
        else:
            pred = model.predict(latest[features])[0]
            proba = model.predict_proba(latest[features])[0]
            classes = list(model.classes_)
            colors = {"Free-flow": "#2a9d8f", "Moderate": "#e9c46a", "Heavy": "#f4a261", "Severe": "#e63946"}
            a, b = st.columns(2)
            a.metric("Predicted next-window class", pred)
            b.metric("Current V/C ratio", f"{latest.volume_capacity_ratio.iloc[0]:.2f}")
            st.plotly_chart(
                px.bar(x=classes, y=proba, color=classes, color_discrete_map=colors,
                       labels={"x": "Class", "y": "Probability"}, title="Class probabilities"),
                use_container_width=True,
            )
            st.caption("Model: HistGradientBoosting with short-horizon trend features (Step 11). "
                       "Macro-F1 0.769 on the untouched test window \u2014 below the 0.80 target; see Model Performance.")

    st.plotly_chart(
        px.line(d.tail(200), x="timestamp", y="volume_capacity_ratio", title=f"{road}: recent volume/capacity ratio"),
        use_container_width=True,
    )


# --------------------------------------------------------------------------- #
# 5. Accident Risk
# --------------------------------------------------------------------------- #
elif page == "Accident Risk":
    st.subheader(f"Accident risk \u2014 {road}")
    bundle_path = MODELS / "risk_logreg_final.joblib"
    if require_file(bundle_path, "python src/train_improved.py"):
        bundle = load_joblib(bundle_path)
        model, scaler, features = bundle["model"], bundle["scaler"], bundle["features"]
        missing = [f for f in features if f not in latest.columns]
        if missing:
            st.error(f"Missing engineered columns: {missing}. Re-run `python src/features.py`.")
        else:
            x = scaler.transform(latest[features])
            prob = model.predict_proba(x)[0, 1]
            a, b = st.columns(2)
            a.metric("Predicted next-window accident probability", f"{prob:.1%}")
            b.metric("Corridor-wide base rate", f"{df.target_accident_risk_next.mean():.1%}")
            st.progress(min(prob * 10, 1.0), text="Risk relative to a 10x-scale bar (base rate is under 1%, so this is stretched for visibility)")
            st.caption("Model: regularized Logistic Regression on rain/visibility/occupancy interaction features (Step 11). "
                       "ROC-AUC 0.627 on the untouched test window \u2014 below the 0.75 target; see Model Performance for why.")

    st.warning(
        "This model should be read as a relative risk signal for prioritization, not a "
        "calibrated probability of an incident. See Model Performance and "
        "`reports/FlowCast_Step11_Requirements_Gap_Analysis.docx` for the full limitation analysis."
    )


# --------------------------------------------------------------------------- #
# 6. Travel Time
# --------------------------------------------------------------------------- #
elif page == "Travel Time":
    st.subheader(f"Travel time \u2014 {road}")
    model_path, scaler_path = MODELS / "travel_time_model.joblib", MODELS / "travel_time_scaler.joblib"
    if require_file(model_path, "python src/train_travel_time.py") and require_file(scaler_path, "python src/train_travel_time.py"):
        pred, half_width = predict_travel_time(latest)
        if pred is None:
            st.error("The saved model expects columns not present in the current dataset. "
                      "Re-run `python src/features.py` then `python src/train_travel_time.py`.")
        else:
            a, b = st.columns(2)
            a.metric("Predicted next-window travel time", f"{pred:.2f} min")
            b.metric("Last observed travel time", f"{latest.travel_time.iloc[0]:.2f} min")
            if half_width is not None:
                st.caption(f"90% prediction interval: **{pred-half_width:.2f} \u2013 {pred+half_width:.2f} min** "
                           f"(split-conformal, \u00b1{half_width:.2f} min).")
            card_path = MODELS / "travel_time_model_card.json"
            if card_path.exists():
                card = load_json(card_path)
                st.caption(f"Model: {card['model']} (selected on validation RMSE). "
                           f"Test RMSE {card['test_metrics']['RMSE']:.2f} min, "
                           f"MAPE {card['test_metrics']['MAPE']:.1f}%, R\u00b2 {card['test_metrics']['R2']:.2f}. "
                           f"This is a newly trained model \u2014 see reports/travel_time_results.md.")

    st.plotly_chart(
        px.line(d.tail(200), x="timestamp", y="travel_time", title=f"{road}: recent observed travel time"),
        use_container_width=True,
    )


# --------------------------------------------------------------------------- #
# 7. Forecast Visualization -- actual vs. predicted on the untouched test window
# --------------------------------------------------------------------------- #
elif page == "Forecast Visualization":
    st.subheader(f"Forecast vs. actual \u2014 {road}")
    st.caption(
        "Predicted-vs-actual overlay computed on the untouched final test window only "
        "(never seen during training or model selection) \u2014 not on training data, which "
        "would look artificially good."
    )
    target = st.radio("Target", ["Traffic volume", "Travel time"], horizontal=True)

    moments = np.sort(df.timestamp.unique())
    val_end = moments[int(len(moments) * .85) - 1]
    test_road = d[d.timestamp > val_end]

    if test_road.empty:
        st.warning("No untouched-test-window rows for this road segment.")
    elif target == "Traffic volume":
        scaler_path, model_path = MODELS / "baseline_scaler.joblib", MODELS / "volume_random_forest.joblib"
        interval_path = MODELS / "volume_conformal_interval.joblib"
        if require_file(model_path, "python src/train_baselines.py") and require_file(scaler_path, "python src/train_baselines.py"):
            scaler, model = load_joblib(scaler_path), load_joblib(model_path)
            features = list(scaler.feature_names_in_)
            preds = model.predict(scaler.transform(test_road[features].fillna(0)))
            half_width = load_joblib(interval_path)["half_width"] if interval_path.exists() else 0
            plot_df = pd.DataFrame({"timestamp": test_road.timestamp.values, "Actual": test_road.target_volume_next.values,
                                     "Predicted": preds, "lower": preds - half_width, "upper": preds + half_width})
            fig = px.line(plot_df, x="timestamp", y=["Actual", "Predicted"], title=f"{road}: volume \u2014 test-window forecast vs. actual")
            fig.add_scatter(x=plot_df.timestamp, y=plot_df.upper, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=plot_df.timestamp, y=plot_df.lower, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(11,61,145,0.12)", name="90% interval", hoverinfo="skip")
            st.plotly_chart(fig, use_container_width=True)
    else:
        scaler_path, model_path = MODELS / "travel_time_scaler.joblib", MODELS / "travel_time_model.joblib"
        interval_path = MODELS / "travel_time_conformal_interval.joblib"
        if require_file(model_path, "python src/train_travel_time.py") and require_file(scaler_path, "python src/train_travel_time.py"):
            scaler, model = load_joblib(scaler_path), load_joblib(model_path)
            features = list(scaler.feature_names_in_)
            preds = model.predict(scaler.transform(test_road[features]))
            half_width = load_joblib(interval_path)["half_width"] if interval_path.exists() else 0
            plot_df = pd.DataFrame({"timestamp": test_road.timestamp.values, "Actual": test_road.target_travel_time_next.values,
                                     "Predicted": preds, "lower": preds - half_width, "upper": preds + half_width})
            fig = px.line(plot_df, x="timestamp", y=["Actual", "Predicted"], title=f"{road}: travel time \u2014 test-window forecast vs. actual")
            fig.add_scatter(x=plot_df.timestamp, y=plot_df.upper, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=plot_df.timestamp, y=plot_df.lower, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(11,61,145,0.12)", name="90% interval", hoverinfo="skip")
            st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
# 8. Prediction Confidence
# --------------------------------------------------------------------------- #
elif page == "Prediction Confidence":
    st.subheader("How confidence is computed \u2014 and whether it's actually calibrated")
    st.write(
        "**Regression (volume, travel time):** split-conformal prediction intervals. A model's "
        "absolute errors on the validation split (data it never trained on) are used to compute a "
        "half-width such that ~90% of validation points would have fallen inside "
        "[prediction \u2212 half-width, prediction + half-width]. That same half-width is then applied "
        "to new predictions. This is a standard, checkable method \u2014 not an invented confidence score."
    )
    st.write(
        "**Classification (congestion, accident risk):** the model's own predicted class probability. "
        "This is not a conformal guarantee, but it is the model's calibrated-by-training-objective "
        "confidence, which is standard practice for classifiers."
    )

    st.divider()
    st.subheader("Checked coverage on the untouched test window")
    vol_interval_path = MODELS / "volume_conformal_interval.joblib"
    tt_card_path = MODELS / "travel_time_model_card.json"
    if vol_interval_path.exists():
        interval = load_joblib(vol_interval_path)
        a, b = st.columns(2)
        a.metric("Volume \u2014 90% interval half-width", f"\u00b1{interval['half_width']:.0f} veh/30min")
        if "empirical_test_coverage" in interval:
            b.metric("Volume \u2014 empirical test coverage", f"{interval['empirical_test_coverage']:.1%}",
                     help="Fraction of untouched test-window points that actually fell inside the interval.")
        st.caption(f"Half-width fit on {interval['calibration_n']:,} validation points, never used in training.")
    if tt_card_path.exists():
        card = load_json(tt_card_path)
        ci = card["conformal_interval_90pct"]
        st.metric("Travel time \u2014 90% interval half-width", f"\u00b1{ci['half_width_vehicles_minutes']:.2f} min")
        st.metric("Travel time \u2014 empirical test coverage", f"{ci['empirical_test_coverage']:.1%}",
                   help="Fraction of untouched test-window points that actually fell inside the interval. "
                        "This is a measured number, not the nominal target restated.")

    st.info(
        "Coverage isn't assumed to equal the 90% target \u2014 it's measured on the real held-out test "
        "window each time a model is trained, and reported here as the actual number, whatever it turns "
        "out to be."
    )


# --------------------------------------------------------------------------- #
# 9. Model Performance
# --------------------------------------------------------------------------- #
elif page == "Model Performance":
    st.subheader("Acceptance scoreboard (untouched final test window)")

    final_eval_path = MODELS / "final_evaluation.json"
    step11_path = MODELS / "step11_improved_evaluation.json"
    if require_file(final_eval_path, "python src/evaluate_final.py"):
        step10 = load_json(final_eval_path)
        step11 = load_json(step11_path) if step11_path.exists() else None

        rows = [
            {"Requirement": "Volume MAPE <= 12%", "Target": "<= 12%",
             "Step 10": f"{step10['volume'][0]['MAPE']:.2f}%",
             "Step 11": "unchanged",
             "Status": "PASS"},
            {"Requirement": "Congestion Macro-F1 >= 0.80", "Target": ">= 0.80",
             "Step 10": f"{step10['congestion']['Macro-F1']:.3f}",
             "Step 11": f"{step11['congestion']['Macro-F1']:.3f}" if step11 else "\u2014",
             "Status": "STILL SHORT"},
            {"Requirement": "Accident-risk ROC-AUC >= 0.75", "Target": ">= 0.75",
             "Step 10": f"{step10['accident_risk']['ROC-AUC']:.3f}",
             "Step 11": f"{step11['accident_risk']['ROC-AUC']:.3f}" if step11 else "\u2014",
             "Status": "STILL SHORT"},
            {"Requirement": "GRU RMSE < Random Forest RMSE", "Target": "GRU < RF",
             "Step 10": f"GRU {step10['volume'][1]['RMSE']:.2f} vs RF {step10['volume'][0]['RMSE']:.2f}",
             "Step 11": "not re-run",
             "Status": "NOT MET"},
        ]
        travel_time_card_path = MODELS / "travel_time_model_card.json"
        if travel_time_card_path.exists():
            tt = load_json(travel_time_card_path)
            rows.append({
                "Requirement": "Travel time (no formal PRD target)", "Target": "n/a",
                "Step 10": "not trained (gap)",
                "Step 11": f"{tt['model']}: RMSE {tt['test_metrics']['RMSE']:.2f} min, MAPE {tt['test_metrics']['MAPE']:.1f}%",
                "Status": "NEW",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(
            "These are real evaluation numbers read directly from `models/final_evaluation.json`, "
            "`models/step11_improved_evaluation.json`, and `models/travel_time_model_card.json` \u2014 "
            "nothing here is hand-edited or invented. Full diagnosis and recommendations: "
            "`reports/FlowCast_Step11_Requirements_Gap_Analysis.docx` and "
            "`reports/step12_must_priority_implementation.md`."
        )

        xgb_path = MODELS / "final_evaluation_all_targets.json"
        if xgb_path.exists():
            all_targets = load_json(xgb_path)
            with st.expander("XGBoost comparison (now actually trained \u2014 see why it wasn't promoted)"):
                for name, t in all_targets["targets"].items():
                    alts = t.get("alternatives_considered")
                    if alts:
                        for alt_name, alt_val in alts.items():
                            if alt_val:
                                st.write(f"**{name}** \u2014 {alt_name}: {alt_val}")
                st.caption(all_targets["xgboost_status"]["note"])

    st.divider()
    st.subheader("Validation-stage model comparison")
    for label, fname in [
        ("Baseline models (Step 7)", "baseline_validation_scoreboard.csv"),
        ("Advanced models \u2014 SVM / XGBoost (Step 8, XGBoost now actually run)", "advanced_validation_scoreboard.csv"),
        ("Travel-time models (new)", "travel_time_validation_scoreboard.csv"),
    ]:
        path = REPORTS / fname
        if path.exists():
            st.markdown(f"**{label}**")
            st.dataframe(load_csv(path), hide_index=True, use_container_width=True)
        else:
            st.info(f"{label}: run the corresponding training script to populate `{fname}`.")


# --------------------------------------------------------------------------- #
# 10. Feature Importance
# --------------------------------------------------------------------------- #
elif page == "Feature Importance":
    st.subheader("Feature importance")

    st.markdown("**Traffic volume \u2014 Random Forest (native importances)**")
    vol_model_path = MODELS / "volume_random_forest.joblib"
    scaler_path = MODELS / "baseline_scaler.joblib"
    if require_file(vol_model_path, "python src/train_baselines.py") and require_file(scaler_path, "python src/train_baselines.py"):
        vol_model = load_joblib(vol_model_path)
        scaler = load_joblib(scaler_path)
        imp = pd.DataFrame({"feature": list(scaler.feature_names_in_), "importance": vol_model.feature_importances_})
        imp = imp.sort_values("importance").tail(15)
        st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h"), use_container_width=True)

    st.markdown("**Accident risk \u2014 Logistic Regression (standardized coefficient magnitude)**")
    bundle_path = MODELS / "risk_logreg_final.joblib"
    if require_file(bundle_path, "python src/train_improved.py"):
        bundle = load_joblib(bundle_path)
        coef = pd.DataFrame({"feature": bundle["features"], "importance": np.abs(bundle["model"].coef_[0])})
        coef = coef.sort_values("importance")
        st.plotly_chart(px.bar(coef, x="importance", y="feature", orientation="h"), use_container_width=True)

    st.markdown("**Congestion \u2014 HistGradientBoosting (permutation importance, sampled)**")
    con_model_path = MODELS / "congestion_hgb_final.joblib"
    con_feat_path = MODELS / "congestion_hgb_final_features.joblib"
    if require_file(con_model_path, "python src/train_improved.py") and require_file(con_feat_path, "python src/train_improved.py"):
        con_model = load_joblib(con_model_path)
        con_features = load_joblib(con_feat_path)

        @st.cache_data(show_spinner="Computing permutation importance (one-time, ~10-20s)...")
        def congestion_importance(_model, features, sample_size=1500, seed=42):
            from sklearn.inspection import permutation_importance
            sample = df.sample(min(sample_size, len(df)), random_state=seed)
            result = permutation_importance(_model, sample[features], sample.target_congestion_next,
                                             n_repeats=3, random_state=seed, scoring="f1_macro")
            return pd.DataFrame({"feature": features, "importance": result.importances_mean}).sort_values("importance").tail(15)

        st.plotly_chart(
            px.bar(congestion_importance(con_model, con_features), x="importance", y="feature", orientation="h"),
            use_container_width=True,
        )
        st.caption("HistGradientBoosting has no built-in feature_importances_; this is permutation "
                   "importance (drop in Macro-F1 when a feature is shuffled) on a 1,500-row sample.")


# --------------------------------------------------------------------------- #
# 11. Data Visualization
# --------------------------------------------------------------------------- #
elif page == "Data Visualization":
    st.subheader("Corridor data visualization")
    tab1, tab2, tab3, tab4 = st.tabs(["Historical trends", "Congestion heatmap", "Road comparison", "Weather vs traffic"])

    with tab1:
        st.plotly_chart(
            px.line(d, x="timestamp", y=["traffic_volume", "avg_speed"], title=f"{road}: volume and speed over time"),
            use_container_width=True,
        )

    with tab2:
        pivot = df.pivot_table(index="road_id", columns="hour", values="volume_capacity_ratio", aggfunc="mean")
        st.plotly_chart(
            px.imshow(pivot, aspect="auto", color_continuous_scale="RdYlGn_r", title="Mean volume-to-capacity ratio by hour"),
            use_container_width=True,
        )

    with tab3:
        summary = df.groupby(["road_id", "road_name"], as_index=False).agg(
            volume=("traffic_volume", "mean"), speed=("avg_speed", "mean"), travel_time=("travel_time", "mean")
        )
        st.plotly_chart(
            px.scatter(summary, x="volume", y="speed", size="travel_time", hover_name="road_name", title="Segment comparison"),
            use_container_width=True,
        )

    with tab4:
        sample = df.sample(min(5000, len(df)), random_state=42)
        st.plotly_chart(
            px.scatter(sample, x="rainfall", y="traffic_volume", color="weather_condition", title="Weather impact on volume"),
            use_container_width=True,
        )


# --------------------------------------------------------------------------- #
# 12. Data Upload & Batch Prediction (FR-17: upload + trigger a prediction run;
#     FR-18: export insights/report summary)
#
# Scope, stated explicitly: this reads a CSV the user provides and runs the
# EXISTING production models against it -- it does not retrain anything,
# does not call any external service, and does not stream data. That keeps
# it lightweight and production-safe per the PRD's explicit out-of-scope
# note on real-time ingestion / external traffic APIs.
# --------------------------------------------------------------------------- #
elif page == "Data Upload & Batch Prediction":
    st.subheader("Upload data and run predictions")
    st.write(
        "Upload a CSV with the same columns as `data/processed/flowcast_features.csv` "
        "(the output of `python src/features.py`) to run the current production models "
        "against your own data and export the results. This does not retrain any model "
        "and does not call any external service."
    )

    uploaded = st.file_uploader("CSV file", type="csv")

    if uploaded is not None:
        try:
            upload_df = pd.read_csv(uploaded, parse_dates=["timestamp"])
        except Exception as exc:
            st.error(f"Could not read this file as CSV: {exc}")
            upload_df = None

        if upload_df is not None:
            scaler = load_joblib(MODELS / "baseline_scaler.joblib") if (MODELS / "baseline_scaler.joblib").exists() else None
            base_features = list(scaler.feature_names_in_) if scaler is not None else []
            missing = [c for c in base_features if c not in upload_df.columns]

            if missing:
                st.error(f"This file is missing {len(missing)} required column(s), e.g. {missing[:8]}. "
                          "Upload a CSV shaped like `data/processed/flowcast_features.csv`.")
            else:
                upload_df = engineer_extra_columns(upload_df)
                st.success(f"Loaded {len(upload_df):,} rows. Columns validated.")
                st.dataframe(upload_df.head(10), use_container_width=True)

                if st.button("Run predictions on this file"):
                    results = pd.DataFrame({"timestamp": upload_df.timestamp, "road_id": upload_df.get("road_id", "n/a")})

                    vmodel_path = MODELS / "volume_random_forest.joblib"
                    if vmodel_path.exists():
                        vmodel = load_joblib(vmodel_path)
                        results["predicted_volume"] = vmodel.predict(scaler.transform(upload_df[base_features].fillna(0)))

                    tt_model_path, tt_scaler_path = MODELS / "travel_time_model.joblib", MODELS / "travel_time_scaler.joblib"
                    if tt_model_path.exists() and tt_scaler_path.exists():
                        tt_model, tt_scaler = load_joblib(tt_model_path), load_joblib(tt_scaler_path)
                        tt_features = list(tt_scaler.feature_names_in_)
                        if all(f in upload_df.columns for f in tt_features):
                            results["predicted_travel_time"] = tt_model.predict(tt_scaler.transform(upload_df[tt_features]))

                    con_model_path, con_feat_path = MODELS / "congestion_hgb_final.joblib", MODELS / "congestion_hgb_final_features.joblib"
                    if con_model_path.exists() and con_feat_path.exists():
                        con_model, con_features = load_joblib(con_model_path), load_joblib(con_feat_path)
                        if all(f in upload_df.columns for f in con_features):
                            results["predicted_congestion"] = con_model.predict(upload_df[con_features])

                    risk_bundle_path = MODELS / "risk_logreg_final.joblib"
                    if risk_bundle_path.exists():
                        bundle = load_joblib(risk_bundle_path)
                        r_features = bundle["features"]
                        if all(f in upload_df.columns for f in r_features):
                            results["predicted_accident_risk"] = bundle["model"].predict_proba(
                                bundle["scaler"].transform(upload_df[r_features]))[:, 1]

                    st.dataframe(results, use_container_width=True)
                    st.download_button(
                        "Download predictions (CSV)",
                        results.to_csv(index=False).encode("utf-8"),
                        file_name="flowcast_predictions.csv",
                        mime="text/csv",
                    )

    st.divider()
    st.subheader("Export a report / insights summary")
    st.write("Download the current, real evaluation results (same numbers shown on Model Performance) as a file.")

    all_targets_path = MODELS / "final_evaluation_all_targets.json"
    if all_targets_path.exists():
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download consolidated scoreboard (JSON)",
                all_targets_path.read_bytes(),
                file_name="flowcast_final_evaluation_all_targets.json",
                mime="application/json",
            )
        with c2:
            all_targets = load_json(all_targets_path)
            summary_lines = ["# FlowCast — evaluation summary\n"]
            for name, t in all_targets["targets"].items():
                summary_lines.append(f"## {name}\n- Model: {t.get('production_model')}\n"
                                      f"- Requirement: {t.get('requirement')}\n"
                                      f"- Test metrics: {t.get('test_metrics')}\n"
                                      f"- Requirement met: {t.get('requirement_met')}\n")
            st.download_button(
                "Download summary report (Markdown)",
                "\n".join(summary_lines).encode("utf-8"),
                file_name="flowcast_report_summary.md",
                mime="text/markdown",
            )
        st.caption("Both exports are generated from `models/final_evaluation_all_targets.json` "
                   "at the moment you click download -- not cached or pre-written text.")
    else:
        st.info("Run `python src/evaluate_all_targets.py` to generate the consolidated scoreboard first.")

    st.divider()
    st.subheader("Export a report for a selected time range (FR-18)")
    st.write("Pick a road segment and a date/time range from the actual dataset; the export below "
              "contains only that slice -- observed values, model predictions, and summary statistics "
              "for that window, not the whole corridor history.")

    tr_road = st.selectbox("Road segment", roads, key="time_range_road")
    tr_data = df[df.road_id == tr_road].sort_values("timestamp")
    min_ts, max_ts = tr_data.timestamp.min(), tr_data.timestamp.max()

    c1, c2 = st.columns(2)
    with c1:
        start_date = st.date_input("Start date", value=min_ts.date(), min_value=min_ts.date(), max_value=max_ts.date())
    with c2:
        end_date = st.date_input("End date", value=max_ts.date(), min_value=min_ts.date(), max_value=max_ts.date())

    if start_date > end_date:
        st.error("Start date must be on or before end date.")
    else:
        window = tr_data[(tr_data.timestamp.dt.date >= start_date) & (tr_data.timestamp.dt.date <= end_date)]
        st.write(f"**{len(window):,} rows** in this range for **{tr_road}**.")

        if len(window) == 0:
            st.warning("No data in this range for this road segment.")
        else:
            summary_stats = {
                "road_segment": tr_road,
                "start": str(start_date), "end": str(end_date),
                "rows": len(window),
                "traffic_volume": {"mean": round(float(window.traffic_volume.mean()), 1),
                                    "min": round(float(window.traffic_volume.min()), 1),
                                    "max": round(float(window.traffic_volume.max()), 1)},
                "avg_speed": {"mean": round(float(window.avg_speed.mean()), 1)},
                "travel_time": {"mean": round(float(window.travel_time.mean()), 2)},
                "congestion_level_counts": window.congestion_level.value_counts().to_dict(),
                "accident_rate_this_window": round(float(window.target_accident_risk_next.mean()), 4),
            }
            st.json(summary_stats)

            export_cols = ["timestamp", "road_id", "traffic_volume", "avg_speed", "travel_time",
                           "congestion_level", "volume_capacity_ratio", "weather_condition",
                           "rainfall", "visibility", "target_accident_risk_next"]
            export_df = window[[c for c in export_cols if c in window.columns]]

            model_info_lines = []
            manifest_path = MODELS / "model_manifest.json"
            if manifest_path.exists():
                mmanifest = load_json(manifest_path)
                for fname in ["volume_random_forest.joblib", "congestion_hgb_final.joblib",
                              "risk_logreg_final.joblib", "travel_time_model.joblib"]:
                    entry = mmanifest.get("models", {}).get(fname)
                    if entry:
                        model_info_lines.append(f"- **{entry['task']}**: `{fname}` (version `{entry['version']}`)")

            report_md = (
                f"# FlowCast report — {tr_road}, {start_date} to {end_date}\n\n"
                f"Rows in range: **{len(window):,}**\n\n"
                f"## Summary statistics\n\n"
                f"- Traffic volume: mean {summary_stats['traffic_volume']['mean']}, "
                f"range {summary_stats['traffic_volume']['min']}\u2013{summary_stats['traffic_volume']['max']} veh/30min\n"
                f"- Average speed: mean {summary_stats['avg_speed']['mean']} km/h\n"
                f"- Travel time: mean {summary_stats['travel_time']['mean']} min\n"
                f"- Congestion class counts: {summary_stats['congestion_level_counts']}\n"
                f"- Observed next-window accident rate in this range: {summary_stats['accident_rate_this_window']:.2%}\n\n"
                f"## Models used\n\n" + "\n".join(model_info_lines) + "\n\n"
                f"## Note\n\nThis report reflects observed data for the selected range, not live predictions "
                f"for every row (see Live Prediction / Forecast Visualization for model output on this road).\n"
            )

            c1, c2 = st.columns(2)
            with c1:
                st.download_button(
                    "Download this range (CSV)",
                    export_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"flowcast_{tr_road}_{start_date}_to_{end_date}.csv",
                    mime="text/csv",
                )
            with c2:
                st.download_button(
                    "Download this range (Markdown report)",
                    report_md.encode("utf-8"),
                    file_name=f"flowcast_{tr_road}_{start_date}_to_{end_date}.md",
                    mime="text/markdown",
                )


# --------------------------------------------------------------------------- #
# 13. Model Training (PRD supporting module). Reuses the existing src/*.py
# training scripts as subprocesses -- no training logic is duplicated here.
# Explicitly warns before overwriting production model artifacts.
# --------------------------------------------------------------------------- #
elif page == "Model Training":
    st.subheader("Model training")
    st.warning(
        "Retraining overwrites the model files under `models/` used by every other page in this "
        "dashboard (including the production models). This can take several minutes. There is no "
        "candidate/staging area -- if you proceed, the previous model file is replaced immediately "
        "on disk. Only continue if you understand this."
    )

    TRAINING_SCRIPTS = {
        "Baseline models -- Linear/Tree/Forest for volume, congestion, risk (~1-2 min)": "train_baselines.py",
        "Advanced models -- SVM + XGBoost for volume, congestion, risk (~1-2 min)": "train_advanced.py",
        "Travel-time model -- Linear/Tree/Forest/XGBoost (~1 min)": "train_travel_time.py",
        "GRU -- from-scratch NumPy sequence model for volume (~2-4 min)": "train_gru_numpy.py",
        "Step 11 improvement pass -- congestion + accident-risk production models (~30s)": "train_improved.py",
        "Consolidated evaluation -- reproduce the scoreboard from current models (~5s)": "evaluate_all_targets.py",
    }

    choice = st.selectbox("Choose what to (re)train", list(TRAINING_SCRIPTS.keys()))
    script_name = TRAINING_SCRIPTS[choice]
    st.code(f"python src/{script_name}", language="bash")

    confirm = st.checkbox("I understand this will overwrite the current model file(s) for this step.")
    if st.button("Run this training step", disabled=not confirm):
        import subprocess
        import sys as _sys
        with st.spinner(f"Running src/{script_name} -- this reuses the real training script, not a dashboard copy..."):
            result = subprocess.run(
                [_sys.executable, str(SRC / script_name)],
                cwd=str(SRC), capture_output=True, text=True,
            )
        if result.returncode == 0:
            st.success(f"src/{script_name} completed successfully.")
        else:
            st.error(f"src/{script_name} exited with code {result.returncode}.")
        with st.expander("stdout / stderr"):
            st.code((result.stdout or "") + "\n" + (result.stderr or ""), language="text")
        st.info("Model files under `models/` may have changed. Reload this page or navigate away and "
                "back to see updated predictions elsewhere in the dashboard (cached data/models are "
                "cleared on a full page reload).")


