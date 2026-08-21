"""Travel-time regression (FR-10, FR-07): the one Must-priority prediction
target that was engineered (target_travel_time_next exists in
flowcast_features.csv) but never actually trained anywhere in the original
pipeline. This script trains the same model family required for the other
regression target (Linear Regression, Decision Tree, Random Forest,
XGBoost), selects the winner on the chronological validation split, and
reports its performance on the same untouched final test window used
everywhere else in this project.

Kept as its own script (rather than folded into train_baselines.py /
train_advanced.py) so the already-verified volume/congestion/risk training
code is not touched.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception as exc:
    XGBOOST_AVAILABLE = False
    XGBOOST_ERROR = str(exc).strip().splitlines()[0]

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/flowcast_features.csv'
MODELS = ROOT / 'models'
REPORTS = ROOT / 'reports'
TARGET = 'target_travel_time_next'


def split_by_time(df):
    moments = np.sort(df.timestamp.unique())
    n = len(moments)
    train_end = moments[int(n * .70) - 1]
    val_end = moments[int(n * .85) - 1]
    return (df[df.timestamp <= train_end], df[(df.timestamp > train_end) & (df.timestamp <= val_end)],
            df[df.timestamp > val_end], str(train_end), str(val_end))


def regression_metrics(y_true, y_pred):
    return {
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'RMSE': float(mean_squared_error(y_true, y_pred) ** .5),
        'MAPE': float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        'R2': float(r2_score(y_true, y_pred)),
    }


def run():
    df = pd.read_csv(DATA, parse_dates=['timestamp'])
    features = [x.strip() for x in (MODELS / 'feature_list.txt').read_text().splitlines() if x.strip()]
    train, val, test, train_end, val_end = split_by_time(df)

    scaler = StandardScaler().fit(train[features])
    xtr, xva, xte = scaler.transform(train[features]), scaler.transform(val[features]), scaler.transform(test[features])
    ytr, yva, yte = train[TARGET], val[TARGET], test[TARGET]

    candidates = {
        'Linear Regression': LinearRegression().fit(xtr, ytr),
        'Decision Tree': DecisionTreeRegressor(max_depth=10, min_samples_leaf=8, random_state=42).fit(xtr, ytr),
        # n_estimators matched to the other RF baselines in this project
        # (train_baselines.py uses 20) rather than a larger forest, since
        # the build environment is single-core and 200+ trees on ~126k
        # rows takes several minutes per fit.
        'Random Forest': RandomForestRegressor(n_estimators=60, max_depth=16, min_samples_leaf=4, n_jobs=-1, random_state=42).fit(xtr, ytr),
    }
    if XGBOOST_AVAILABLE:
        candidates['XGBoost'] = XGBRegressor(n_estimators=250, max_depth=6, learning_rate=0.07, subsample=0.9,
                                              colsample_bytree=0.9, n_jobs=4, random_state=42).fit(xtr, ytr)

    # Constructor hyperparameters only, via the standard sklearn/XGBoost
    # .get_params() API -- captured for every candidate up front, before
    # selection, so this is independent of which model ends up winning.
    def json_safe_params(estimator):
        safe = {}
        for k, v in estimator.get_params().items():
            try:
                json.dumps(v)
                safe[k] = v
            except TypeError:
                safe[k] = str(v)
        return safe

    candidate_hyperparameters = {name: json_safe_params(model) for name, model in candidates.items()}

    validation_scores = []
    for name, model in candidates.items():
        m = regression_metrics(yva, model.predict(xva))
        validation_scores.append({'model': name, **m})
    pd.DataFrame(validation_scores).to_csv(REPORTS / 'travel_time_validation_scoreboard.csv', index=False)

    winner_name = min(validation_scores, key=lambda r: r['RMSE'])['model']
    winner = candidates[winner_name]

    test_pred = winner.predict(xte)
    test_metrics = regression_metrics(yte, test_pred)

    # Split-conformal prediction interval (see src/uncertainty.py) computed
    # here for the selected travel-time model, reusing the same validation
    # residuals that would be used for volume.
    from uncertainty import fit_conformal_interval, evaluate_coverage
    interval = fit_conformal_interval(yva.to_numpy(), winner.predict(xva), alpha=0.1)
    coverage = evaluate_coverage(yte.to_numpy(), test_pred, interval['half_width'])

    joblib.dump(winner, MODELS / 'travel_time_model.joblib')
    joblib.dump(scaler, MODELS / 'travel_time_scaler.joblib')
    joblib.dump(interval, MODELS / 'travel_time_conformal_interval.joblib')

    card = {
        'model': winner_name,
        'selected_model': winner_name,
        'candidate_models': list(candidates.keys()),
        'target': TARGET,
        'task_type': 'regression',
        'feature_set': features,
        'feature_count': len(features),
        'training_window': {'train_end': train_end, 'validation_end': val_end},
        # IMPORTANT: use .get_params() (the sklearn/XGBoost-standard API for
        # constructor hyperparameters), never vars(winner)/winner.__dict__.
        # vars() on a FITTED estimator returns its entire instance state,
        # which for RandomForestRegressor includes `estimators_` -- a list
        # of the individual fitted DecisionTreeRegressor trees -- and for
        # other estimators can include large fitted arrays. None of that is
        # JSON-serializable, and it's not "hyperparameters" anyway.
        # get_params() returns only the constructor arguments (max_depth,
        # n_estimators, learning_rate, ...), which are always simple,
        # serializable values.
        'hyperparameters': candidate_hyperparameters[winner_name],
        'candidate_hyperparameters': candidate_hyperparameters,
        'validation_scoreboard': validation_scores,
        'test_metrics': test_metrics,
        'conformal_interval_90pct': {
            'half_width_vehicles_minutes': interval['half_width'],
            'method': 'split conformal, symmetric absolute-residual quantile on the validation split',
            'nominal_coverage': 0.90,
            'empirical_test_coverage': coverage,
        },
        'xgboost_available': XGBOOST_AVAILABLE,
        'note': 'Newly trained model. target_travel_time_next existed as an engineered '
                'column in flowcast_features.csv but had no trained model anywhere in '
                'the prior pipeline (Step 1-11) — this closes that Must-priority gap (FR-10).',
    }
    # default=str (not default=float) as a last-resort safety net: if some
    # future candidate model has a constructor param that isn't natively
    # JSON-serializable (e.g. a numpy scalar), stringify it rather than
    # crash -- float() is not a safe universal fallback, as this exact bug
    # demonstrated.
    (MODELS / 'travel_time_model_card.json').write_text(json.dumps(card, indent=2, default=str))

    scoreboard_lines = "\n".join(
        "| " + " | ".join(str(row[c]) for c in pd.DataFrame(validation_scores).columns) + " |"
        for row in validation_scores
    )
    header = "| " + " | ".join(pd.DataFrame(validation_scores).columns) + " |"
    sep = "|" + "|".join("---" for _ in pd.DataFrame(validation_scores).columns) + "|"
    (REPORTS / 'travel_time_results.md').write_text(
        f"# Travel-time regression — model selection & test result\n\n"
        f"## Validation scoreboard (chronological split, selection only)\n\n"
        f"{header}\n{sep}\n{scoreboard_lines}\n\n"
        f"**Selected model: {winner_name}** (lowest validation RMSE).\n\n"
        f"## Untouched final test window\n\n"
        f"| Metric | Value |\n|---|---:|\n"
        + "\n".join(f"| {k} | {v:.3f} |" for k, v in test_metrics.items())
        + f"\n\n## 90% prediction interval (split conformal)\n\n"
        f"Half-width: **±{interval['half_width']:.2f} minutes**. "
        f"Empirical coverage on the untouched test window: **{coverage:.1%}** "
        f"(nominal target: 90%).\n"
    )

    print(json.dumps({'selected_model': winner_name, 'test_metrics': test_metrics,
                       'conformal_half_width': interval['half_width'], 'empirical_coverage': coverage}, indent=2))


if __name__ == '__main__':
    run()
