"""Step 12: consolidated final scoreboard across all four PRD prediction
targets (volume, congestion, accident risk, travel time), plus the
now-real XGBoost comparison and the new uncertainty-quantification results.

This does NOT re-run any existing evaluation -- it reads the real,
already-computed artifacts from evaluate_final.py, train_improved.py,
train_advanced.py, and train_travel_time.py and assembles them into one
place. If any of those numbers change (because a script upstream is
re-run), running this script again picks up the new numbers automatically
-- nothing here is a hand-typed copy of a metric.
"""
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
REPORTS = ROOT / 'reports'


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def run():
    step10 = load_json(MODELS / 'final_evaluation.json')
    step11 = load_json(MODELS / 'step11_improved_evaluation.json')
    travel_time_card = load_json(MODELS / 'travel_time_model_card.json')
    advanced_card = load_json(MODELS / 'advanced_model_card.json')
    import joblib
    vol_interval = joblib.load(MODELS / 'volume_conformal_interval.joblib') if (MODELS / 'volume_conformal_interval.joblib').exists() else None

    advanced_scores = pd.read_csv(REPORTS / 'advanced_validation_scoreboard.csv') if (REPORTS / 'advanced_validation_scoreboard.csv').exists() else None

    def xgb_row(task):
        if advanced_scores is None:
            return None
        r = advanced_scores[(advanced_scores.task == task) & (advanced_scores.model == 'XGBoost')]
        return r.iloc[0].dropna().to_dict() if len(r) else None

    scoreboard = {
        'test_window': step10['test_window'] if step10 else None,
        'targets': {
            'traffic_volume': {
                'task_type': 'regression',
                'requirement': 'MAPE <= 12%',
                'production_model': 'Random Forest',
                'test_metrics': step10['volume'][0] if step10 else None,
                'requirement_met': step10['acceptance']['volume_mape_le_12'] if step10 else None,
                'alternatives_considered': {
                    'NumPy GRU (test)': step10['volume'][1] if step10 else None,
                    'XGBoost (validation only -- not re-evaluated on test since it did not beat RF on validation RMSE)': xgb_row('volume'),
                },
                'uncertainty': {
                    'method': 'split conformal (90% target coverage)',
                    'half_width': vol_interval['half_width'] if vol_interval else None,
                    'empirical_test_coverage': vol_interval.get('empirical_test_coverage') if vol_interval else None,
                } if vol_interval else None,
            },
            'congestion': {
                'task_type': 'classification (4-class)',
                'requirement': 'Macro-F1 >= 0.80',
                'production_model': 'HistGradientBoosting (Step 11)',
                'test_metrics': step11['congestion'] if step11 else None,
                'requirement_met': step11['acceptance']['congestion_macro_f1_ge_080'] if step11 else None,
                'prior_candidate (Step 10, superseded)': step10['congestion'] if step10 else None,
                'alternatives_considered': {
                    'XGBoost (validation only)': xgb_row('congestion'),
                },
            },
            'accident_risk': {
                'task_type': 'classification (binary)',
                'requirement': 'ROC-AUC >= 0.75',
                'production_model': 'Logistic Regression (Step 11)',
                'test_metrics': step11['accident_risk'] if step11 else None,
                'requirement_met': step11['acceptance']['risk_auc_ge_075'] if step11 else None,
                'prior_candidate (Step 10, superseded)': step10['accident_risk'] if step10 else None,
                'alternatives_considered': {
                    'XGBoost (validation only)': xgb_row('accident risk'),
                },
            },
            'travel_time': {
                'task_type': 'regression',
                'requirement': 'no formal PRD target set; evaluated on the same RMSE/MAE/MAPE/R2 protocol as volume',
                'production_model': travel_time_card['model'] if travel_time_card else None,
                'test_metrics': travel_time_card['test_metrics'] if travel_time_card else None,
                'requirement_met': None,
                'uncertainty': travel_time_card['conformal_interval_90pct'] if travel_time_card else None,
                'note': travel_time_card['note'] if travel_time_card else None,
            },
        },
        'xgboost_status': {
            'available': advanced_card['xgboost_available'] if advanced_card else None,
            'note': 'XGBoost is now actually trained and evaluated (previously skipped due to a missing '
                    'native library on the original dev machine). It did not outperform the currently '
                    'deployed production models on validation for congestion or accident risk, and was '
                    'close-but-not-better than Random Forest for volume, so production model selections '
                    'were left unchanged per the no-unnecessary-retraining constraint.',
        },
    }

    n_met = sum(1 for t in scoreboard['targets'].values() if t.get('requirement_met'))
    n_with_target = sum(1 for t in scoreboard['targets'].values() if t.get('requirement_met') is not None)
    scoreboard['summary'] = {
        'targets_with_a_formal_pass_fail_bar': n_with_target,
        'targets_meeting_their_bar': n_met,
        'note': 'travel_time has no PRD-specified target threshold, so it is reported but not counted '
                'as pass/fail here.',
    }

    (MODELS / 'final_evaluation_all_targets.json').write_text(json.dumps(scoreboard, indent=2, default=float))
    print(json.dumps(scoreboard['summary'], indent=2))
    return scoreboard


if __name__ == '__main__':
    run()
