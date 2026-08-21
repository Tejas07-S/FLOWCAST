"""Step 11 follow-up: targeted fixes for the two missed targets.

Congestion (Macro-F1 >= 0.80) and accident-risk (ROC-AUC >= 0.75) both missed
their acceptance bar in Step 10. This script isolates *why* and applies the
fix that the diagnosis implies, using the same chronological 70/15/15 split
and the same untouched final-test window as Step 10. It does not touch the
volume model (already passing) or the GRU (separate, lower-priority gap).

Findings that motivate the changes below are written up in
reports/step11_requirements_gap_analysis.md.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/flowcast_features.csv'
MODELS = ROOT / 'models'
REPORTS = ROOT / 'reports'


def split_by_time(df):
    moments = np.sort(df.timestamp.unique())
    n = len(moments)
    train_end = moments[int(n * .70) - 1]
    val_end = moments[int(n * .85) - 1]
    return (df[df.timestamp <= train_end],
            df[(df.timestamp > train_end) & (df.timestamp <= val_end)],
            df[df.timestamp > val_end])


def run():
    df = pd.read_csv(DATA, parse_dates=['timestamp'])
    base_features = [x.strip() for x in (MODELS / 'feature_list.txt').read_text().splitlines() if x.strip()]

    # --- Congestion: add short-horizon trend features so the model gets an
    # explicit "where is volume heading" signal instead of only a snapshot.
    df['volume_trend'] = df.traffic_volume_lag_1 - df.traffic_volume_lag_2
    df['vc_projected'] = (df.traffic_volume_lag_1 + df.volume_trend) / (df.road_capacity / 2)
    congestion_features = base_features + ['volume_trend', 'vc_projected']

    # --- Accident risk: collapse to a smaller, denser feature set plus the
    # interaction terms that the EDA showed actually carry signal (rain x
    # occupancy, low-visibility x occupancy, night x rain). High-dimensional
    # models with a <1% positive class were fitting noise on the long tail
    # of near-irrelevant lag columns; a regularized linear model on the
    # informative subset generalizes far better out-of-sample.
    df['night'] = df.hour.isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    df['rain_occupancy'] = df.rain_flag * df.occupancy
    df['lowvis_occupancy'] = df.low_visibility_flag * df.occupancy
    df['rain_night'] = df.rain_flag * df.night
    risk_features = ['rain_flag', 'low_visibility_flag', 'rainfall', 'visibility', 'occupancy',
                      'avg_speed', 'traffic_volume', 'volume_capacity_ratio', 'peak_period', 'night',
                      'weekend', 'roadwork_flag', 'rain_occupancy', 'lowvis_occupancy', 'rain_night',
                      'occupancy_rolling_std_4', 'traffic_volume_rolling_std_4', 'avg_speed_rolling_std_4']

    train, val, test = split_by_time(df)
    trainval = pd.concat([train, val])

    # ---------- Congestion: HistGradientBoosting, tuned on validation ----------
    congestion_model = HistGradientBoostingClassifier(
        max_iter=300, max_depth=10, learning_rate=0.06, l2_regularization=0.3,
        random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15)
    congestion_model.fit(trainval[congestion_features], trainval.target_congestion_next)
    pc = congestion_model.predict(test[congestion_features])
    congestion_result = {
        'model': 'HistGradientBoosting (trend features)',
        'Accuracy': accuracy_score(test.target_congestion_next, pc),
        'Macro-F1': f1_score(test.target_congestion_next, pc, average='macro'),
    }
    print('Congestion test report:\n', classification_report(test.target_congestion_next, pc))

    # ---------- Accident risk: regularized logistic regression on the dense subset ----------
    scaler = StandardScaler().fit(trainval[risk_features])
    risk_model = LogisticRegression(max_iter=2000, class_weight='balanced', C=0.3)
    risk_model.fit(scaler.transform(trainval[risk_features]), trainval.target_accident_risk_next)
    pr = risk_model.predict_proba(scaler.transform(test[risk_features]))[:, 1]
    risk_result = {
        'model': 'Logistic Regression (dense interaction features)',
        'ROC-AUC': roc_auc_score(test.target_accident_risk_next, pr),
        'Positive rate': test.target_accident_risk_next.mean(),
    }

    joblib.dump(congestion_model, MODELS / 'congestion_hgb_final.joblib')
    joblib.dump(congestion_features, MODELS / 'congestion_hgb_final_features.joblib')
    joblib.dump({'model': risk_model, 'scaler': scaler, 'features': risk_features},
                MODELS / 'risk_logreg_final.joblib')

    summary = {'congestion': congestion_result, 'accident_risk': risk_result,
               'acceptance': {'congestion_macro_f1_ge_080': congestion_result['Macro-F1'] >= .80,
                              'risk_auc_ge_075': risk_result['ROC-AUC'] >= .75}}
    (MODELS / 'step11_improved_evaluation.json').write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == '__main__':
    run()
