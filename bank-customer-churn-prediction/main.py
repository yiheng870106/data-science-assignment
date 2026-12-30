import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

SEED = 42
TARGET = 'Exited'
NUM = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
CAT = ['Geography', 'Gender', 'HasCrCard', 'IsActiveMember']
FEATURES = NUM + CAT
CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)


def build_pipeline(model):
  preprocess = ColumnTransformer([
      ('num', Pipeline([('scale', StandardScaler())]), NUM),
      ('cat', Pipeline([('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), CAT)
  ])

  return Pipeline([
      ('preprocess', preprocess),
      ('model', model)
  ])


def score(y_true, y_prob, threshold=0.5):
  # return cm, metrics
  y_prob = np.asarray(y_prob)
  y_pred = (y_prob >= threshold).astype(int)

  return confusion_matrix(y_true, y_pred, labels=[0, 1]), {
    "threshold": threshold,
    "roc_auc": roc_auc_score(y_true, y_prob),
    "average_precision": average_precision_score(y_true, y_prob),
    "log_loss": log_loss(y_true, y_prob, labels=[0, 1]),
    "f1": f1_score(y_true, y_pred, zero_division=0),
    "precision": precision_score(y_true, y_pred, zero_division=0),
    "recall": recall_score(y_true, y_pred, zero_division=0),
  }


def threshold_table(y_true, y_prob):
  precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
  precision, recall = precision[:-1], recall[:-1]
  total = precision+recall
  f1 = np.divide(2*precision*recall, total, out=np.zeros_like(total), where=total>0)

  return pd.DataFrame({
      'threshold': thresholds,
      'precision': precision,
      'recall': recall,
      'f1': f1,
  })


def save_plot(fig, path):
  fig.tight_layout()
  fig.savefig(path, dpi=150, bbox_inches='tight')
  plt.close(fig)


def tune(pipeline, param_grid, X_train, y_train, path):
  search = GridSearchCV(
      pipeline, param_grid=param_grid, scoring='roc_auc', cv=CV,
      return_train_score=True, refit=False, error_score='raise',
  )
  search.fit(X_train, y_train)
  pd.DataFrame(search.cv_results_).sort_values('rank_test_score').to_csv(path, index=False)
  return pipeline.set_params(**search.best_params_)


def fit_candidates(train, val, METRICS_DIR, tune_models):
  X_train = train[NUM+CAT]
  y_train = train[TARGET]
  X_val = val[NUM+CAT]
  y_val = val[TARGET]

  results = []
  models = {}
  val_outputs = {}

  def run(name, pipeline):
    if name in models:
      raise ValueError('name exists')

    oof_prob = cross_val_predict(
        pipeline, X_train, y_train, cv=CV, method='predict_proba',
    )[:, 1]
    oof_table = threshold_table(y_train, oof_prob)
    # use the higher threshold if there is a tie
    best = oof_table.sort_values(['f1', 'threshold'], ascending=False).iloc[0]
    threshold = best['threshold']

    pipeline.fit(X_train, y_train)
    train_prob = pipeline.predict_proba(X_train)[:, 1]
    val_prob = pipeline.predict_proba(X_val)[:, 1]
    rows = []
    for split, rule, y_true, prob, cutoff in [
        ('oof_threshold_selection', 'cv_f1', y_train, oof_prob, threshold),
        ('train', 'cv_f1', y_train, train_prob, threshold),
        ('val', 'default', y_val, val_prob, 0.5),
        ('val', 'cv_f1', y_val, val_prob, threshold),
    ]:
      cm, metrics = score(y_true, prob, cutoff)
      rows.append({'name': name, 'split': split, 'threshold_rule': rule, **metrics})
      if split=='val' and rule=='cv_f1':
        val_outputs[name] = {'prob': val_prob, 'cm': cm, 'threshold': threshold}
    results.extend(rows)
    models[name] = pipeline
    print(f'evaluated {name}', flush=True)


  run('logistic', build_pipeline(LogisticRegression()))
  run('hist_gradient_boosting', build_pipeline(HistGradientBoostingClassifier(random_state=SEED)))
  run('random_forest', build_pipeline(RandomForestClassifier(min_samples_leaf=5, random_state=SEED)))

  if tune_models:
    rf = tune(
        build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1)),
        {'model__min_samples_leaf': [5, 20, 50]},
        X_train, y_train, METRICS_DIR / 'rf_grid_search.csv',
    )
    run('random_forest_best', rf)
    hist = tune(
        build_pipeline(HistGradientBoostingClassifier(random_state=SEED)),
        {'model__max_leaf_nodes': [15, 31, 63], 'model__min_samples_leaf': [20, 100]},
        X_train, y_train, METRICS_DIR / 'hist_grid_search.csv',
    )
    run('hist_gradient_boosting_best', hist)

  return models, val_outputs, pd.DataFrame(results)

def plot_results(data, y_val, val_outputs, METRICS_DIR, PLOTS_DIR):
  # class distribution
  fig, ax = plt.subplots(figsize=(5, 4))
  data[TARGET].value_counts().sort_index().plot.bar(ax=ax, rot=0)
  ax.set(xlabel='Exited', ylabel='Count', title='Target distribution')
  save_plot(fig, PLOTS_DIR / 'class_distribution.png')

  # confusion matrices and curves
  roc_fig, roc_ax = plt.subplots(figsize=(6, 5))
  pr_fig, pr_ax = plt.subplots(figsize=(7, 5))
  cm_rows = []
  pr_rows = []

  for name, output in val_outputs.items():
    val_prob = output['prob']
    threshold = output['threshold']
    cm = output['cm']
    tn, fp, fn, tp = cm.ravel()
    cm_rows.append({'name': name, 'threshold': threshold,
                    'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp})

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=[0, 1]).plot(ax=ax, colorbar=False)
    ax.set_title(f'{name} | CV F1 threshold = {threshold:.4f}')
    save_plot(fig, PLOTS_DIR / f'cm_{name}.png')

    RocCurveDisplay.from_predictions(y_val, val_prob, name=name, ax=roc_ax)

    table = threshold_table(y_val, val_prob)
    PrecisionRecallDisplay.from_predictions(y_val, val_prob, name=name, ax=pr_ax)
    color = pr_ax.lines[-1].get_color()

    for target_recall, marker in [(0.60, 'o'), (0.80, 's')]:
      point = table.loc[table['recall'].ge(target_recall)].sort_values(
          ['precision', 'threshold'], ascending=False,
      ).iloc[0]
      pr_ax.scatter(point['recall'], point['precision'], color=color,
                    marker=marker, zorder=3)
      pr_rows.append({'name': name, 'recall_target': target_recall, **point.to_dict()})

  roc_ax.plot([0, 1], [0, 1], '--', color='gray')
  roc_ax.set_title('Validation ROC curves')
  save_plot(roc_fig, PLOTS_DIR / 'roc_curves.png')

  pr_ax.axhline(y_val.mean(), color='gray', linestyle='--', label='Positive rate')
  pr_ax.scatter([], [], marker='o', color='black', label='Recall ≥ 60%')
  pr_ax.scatter([], [], marker='s', color='black', label='Recall ≥ 80%')
  pr_ax.set(xlabel='Recall', ylabel='Precision', title='Validation PR curves')
  pr_ax.legend()
  save_plot(pr_fig, PLOTS_DIR / 'pr_curves.png')

  pd.DataFrame(cm_rows).to_csv(METRICS_DIR / 'confusion_matrices.csv', index=False)
  pr_df = pd.DataFrame(pr_rows)
  pr_df.to_csv(METRICS_DIR / 'pr_recall_targets.csv', index=False)

def analyze_errors(val, output, METRICS_DIR):
  # error analysis
  error_df = val.copy()
  error_df['prob'] = output['prob']
  error_df['pred'] = (error_df['prob'] >= output['threshold']).astype(int)

  actual = error_df[TARGET].eq(1)
  pred = error_df['pred'].eq(1)

  error_df['tn'] = ~actual & ~pred
  error_df['fp'] = ~actual & pred
  error_df['fn'] = actual & ~pred
  error_df['tp'] = actual & pred

  error_df['AgeGroup'] = pd.cut(
      error_df['Age'], bins=[-np.inf, 30, 40, 50, 60, np.inf],
  )
  error_df['ZeroBalance'] = error_df['Balance'].eq(0)

  error_tables = []

  for col in ['AgeGroup', 'Geography', 'NumOfProducts',
              'IsActiveMember', 'ZeroBalance']:
    table = error_df.groupby(col, observed=True, dropna=False).agg(
        rows=(TARGET, 'size'),
        churn_rate=(TARGET, 'mean'),
        tn=('tn', 'sum'),
        fp=('fp', 'sum'),
        fn=('fn', 'sum'),
        tp=('tp', 'sum'),
    )
    table['miss_rate'] = table['fn'] / (table['fn'] + table['tp']).replace(0, np.nan)
    table['false_positive_rate'] = (
        table['fp'] / (table['fp'] + table['tn']).replace(0, np.nan)
    )
    error_tables.append(
        table.reset_index().rename(columns={col: 'group'}).assign(feature=col)
    )

  error_summary = pd.concat(error_tables, ignore_index=True)
  error_summary.to_csv(METRICS_DIR / 'error_analysis.csv', index=False)
  return error_df

def group_overlap(df):
  groups = pd.DataFrame({
      'A: Age <= 40': df['Age'].le(40),
      'B: NumOfProducts == 2': df['NumOfProducts'].eq(2),
      'C: IsActiveMember == 1': df['IsActiveMember'].eq(1),
  })
  group_sizes = groups.sum()
  rows = []

  for size in (2, 3):
    for members in combinations(groups.columns, size):
      overlap_count = groups[list(members)].all(axis=1).sum()
      row = {
          'intersection': ' ∩ '.join(name[0] for name in members),
          'overlap_rows': overlap_count,
      }

      for name in members:
        n = group_sizes[name]
        row[f'% of {name[0]}'] = 100 * overlap_count / n if n else np.nan

      rows.append(row)

  return group_sizes.rename('rows').to_frame(), pd.DataFrame(rows).round(1)



def subgroup_mask(df):
  return (
      df['Age'].le(40)
      | df['NumOfProducts'].eq(2)
      | df['IsActiveMember'].eq(1)
  )


def compare_subgroup_training(train, val, models, METRICS_DIR):
  train_subset = train.loc[subgroup_mask(train)]
  val_subset = val.loc[subgroup_mask(val)]

  features = NUM+CAT
  X_train_subset = train_subset[features]
  y_train_subset = train_subset[TARGET]
  X_val_subset = val_subset[features]
  y_val_subset = val_subset[TARGET]

  print(f'train subset: {len(train_subset):,} / {len(train):,}')
  print(f'val subset: {len(val_subset):,} / {len(val):,}')
  print(f'val subset churn rate: {y_val_subset.mean():.2%}')

  subgroup_rows = []

  for name in ['logistic', 'hist_gradient_boosting', 'random_forest']:
    full_model = models[name]
    subset_model = clone(full_model)
    subset_model.fit(X_train_subset, y_train_subset)

    for training_data, model in [
        ('full_train', full_model),
        ('train_subset', subset_model),
    ]:
      prob = model.predict_proba(X_val_subset)[:, 1]

      subgroup_rows.append({
          'name': name,
          'training_data': training_data,
          'roc_auc': roc_auc_score(y_val_subset, prob),
          'average_precision': average_precision_score(y_val_subset, prob),
          'log_loss': log_loss(y_val_subset, prob, labels=[0, 1]),
      })

  subgroup_results = pd.DataFrame(subgroup_rows)
  subgroup_results.to_csv(METRICS_DIR / 'subgroup_training_comparison.csv', index=False)

def compare_customer_id(data, train, val, raw_model, METRICS_DIR):
  features = NUM+CAT
  features_with_id = features+['CustomerId']

  without_id = clone(raw_model)
  with_id = clone(raw_model)
  with_id_preprocess = with_id.named_steps['preprocess']
  with_id_preprocess.set_params(
      transformers=with_id_preprocess.transformers + [
          ('customer_id', TargetEncoder(target_type='binary', cv=3, random_state=SEED), ['CustomerId']),
      ]
  )

  group_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
  group_train_idx, group_val_idx = next(group_cv.split(
      data[features], data[TARGET], groups=data['CustomerId'],
  ))

  id_rows = []

  for split_name, fit_df, eval_df in [
      ('row_split', train, val),
      ('customer_group_split', data.iloc[group_train_idx], data.iloc[group_val_idx]),
  ]:
    seen_share = eval_df['CustomerId'].isin(fit_df['CustomerId']).mean()

    for version, pipeline, cols in [
        ('without_id', without_id, features),
        ('with_id', with_id, features_with_id),
    ]:
      model = clone(pipeline)
      model.fit(fit_df[cols], fit_df[TARGET])
      prob = model.predict_proba(eval_df[cols])[:, 1]

      id_rows.append({
          'split': split_name,
          'version': version,
          'seen_customer_id_share': seen_share,
          'roc_auc': roc_auc_score(eval_df[TARGET], prob),
          'average_precision': average_precision_score(eval_df[TARGET], prob),
          'log_loss': log_loss(eval_df[TARGET], prob, labels=[0, 1]),
      })

  id_results = pd.DataFrame(id_rows)
  id_results.to_csv(METRICS_DIR / 'customer_id_comparison.csv', index=False)

def compare_calibration(raw_model, train, val, val_prob_raw, METRICS_DIR, PLOTS_DIR):
  X_train, y_train = train[FEATURES], train[TARGET]
  X_val, y_val = val[FEATURES], val[TARGET]
  calibrated_model = CalibratedClassifierCV(
      estimator=clone(raw_model), method='sigmoid', cv=CV, ensemble=False,
  )
  calibrated_model.fit(X_train, y_train)

  val_prob_cal = calibrated_model.predict_proba(X_val)[:, 1]
  calibration_rows = []

  fig, ax = plt.subplots(figsize=(6, 5))
  for version, prob in [('raw', val_prob_raw), ('sigmoid', val_prob_cal)]:
    calibration_rows.append({
        'version': version,
        'log_loss': log_loss(y_val, prob, labels=[0, 1]),
        'brier_score': brier_score_loss(y_val, prob),
        'roc_auc': roc_auc_score(y_val, prob),
    })
    CalibrationDisplay.from_predictions(
        y_val, prob, n_bins=10, strategy='quantile', name=version, ax=ax,
        ref_line=(version=='raw'),
    )
  ax.set_title('Validation calibration')
  save_plot(fig, PLOTS_DIR / 'calibration.png')

  calibration_df = pd.DataFrame(calibration_rows)
  calibration_df.to_csv(METRICS_DIR / 'calibration.csv', index=False)

def predict_test(data, test, raw_model, PRED_DIR):
  final_model = clone(raw_model)
  final_model.fit(data[FEATURES], data[TARGET])
  probabilities = final_model.predict_proba(test[FEATURES])[:, 1]
  if not np.isfinite(probabilities).all() or not ((0 <= probabilities) & (probabilities <= 1)).all():
    raise ValueError('test predictions must be finite probabilities in [0, 1]')
  path = PRED_DIR / 'test_predictions.csv'
  pd.DataFrame({'id': test['id'], TARGET: probabilities}).to_csv(path, index=False)
  print(f'saved {len(test):,} predictions to {path}')


def main():
  parser = argparse.ArgumentParser(description='Train, evaluate, and predict bank customer churn.')
  parser.add_argument('--train', type=Path, default=Path('train.csv'))
  parser.add_argument('--test', type=Path, default=Path('test.csv'))
  parser.add_argument('--output-dir', type=Path, default=Path('output'))
  parser.add_argument('--baseline-only', action='store_true', help='Skip both hyperparameter searches.')
  parser.add_argument(
      '--diagnostics', action=argparse.BooleanOptionalAction, default=True,
      help='Run the exploratory analyses (enabled by default).',
  )
  args = parser.parse_args()

  data = pd.read_csv(args.train)
  test = pd.read_csv(args.test)
  extra_train_cols = ['CustomerId'] if args.diagnostics else []
  for label, frame, required in [
      ('train', data, FEATURES + [TARGET] + extra_train_cols),
      ('test', test, FEATURES + ['id']),
  ]:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
      raise ValueError(f'missing {label} columns: {missing}')
  if data[TARGET].isna().any() or set(data[TARGET].unique()) != {0, 1}:
    raise ValueError('training target Exited must contain both classes 0 and 1')
  if test.empty or test['id'].isna().any() or not test['id'].is_unique:
    raise ValueError('test must contain rows with unique, non-missing IDs')

  metrics_dir = args.output_dir / 'metrics'
  plots_dir = args.output_dir / 'plots'
  pred_dir = args.output_dir / 'predictions'
  for path in (metrics_dir, plots_dir, pred_dir):
    path.mkdir(parents=True, exist_ok=True)

  train, val = train_test_split(
      data, test_size=0.2, random_state=SEED, stratify=data[TARGET],
  )
  models, val_outputs, results = fit_candidates(train, val, metrics_dir, not args.baseline_only)
  results.to_csv(metrics_dir / 'results.csv', index=False)
  val_results = results.loc[
      results['split'].eq('val') & results['threshold_rule'].eq('cv_f1')
  ].sort_values('roc_auc', ascending=False, kind='stable')
  selected_name = val_results.iloc[0]['name']
  print(val_results.round(4).to_string(index=False))
  print('selected on validation ROC-AUC:', selected_name)
  selected_metrics = results.loc[
      results['name'].eq(selected_name) & results['split'].eq('val')
  ].assign(probability_version='raw')
  selected_metrics.to_csv(metrics_dir / 'selected_model_validation.csv', index=False)

  selected_output = val_outputs[selected_name]
  raw_model = models[selected_name]
  plot_results(data, val[TARGET], val_outputs, metrics_dir, plots_dir)

  if args.diagnostics:
    errors = analyze_errors(val, selected_output, metrics_dir)
    overlaps = []
    for label, subset in [('validation', errors), ('false_negatives', errors.loc[errors['fn']])]:
      sizes, overlap = group_overlap(subset)
      sizes.to_csv(metrics_dir / f'group_sizes_{label}.csv', index_label='group')
      overlaps.append(overlap.assign(population=label))
    pd.concat(overlaps, ignore_index=True).to_csv(metrics_dir / 'group_overlap.csv', index=False)
    compare_subgroup_training(train, val, models, metrics_dir)
    compare_customer_id(data, train, val, raw_model, metrics_dir)
    compare_calibration(raw_model, train, val, selected_output['prob'], metrics_dir, plots_dir)

  predict_test(data, test, raw_model, pred_dir)


if __name__ == '__main__':
  main()
