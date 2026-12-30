# Bank Customer Churn Prediction

The script estimates the probability that a customer exits the bank (`Exited = 1`). On a stratified 80/20 split of the labeled data, HistGradientBoosting achieved a validation ROC-AUC of **0.8897**, average precision of **0.7297**, and log loss of **0.3195**. The final pipeline was refit on all 165,034 labeled rows. The recorded experiment generated 110,023 test predictions.

## Run

With Python 3.12 and the dependencies in `requirements.txt` installed, place `train.csv` and `test.csv` next to `main.py`.

```bash
python main.py
```

## Outputs

| File | Contents |
|---|---|
| `output/predictions/test_predictions.csv` | One row per test ID in the original order. The `Exited` column contains the raw predicted probability. |
| `output/metrics/results.csv` | ROC-AUC, average precision, log loss, F1, precision, and recall across training, out-of-fold threshold selection, and validation. |
| `output/metrics/selected_model_validation.csv` | Validation metrics for the selected model at the default 0.5 threshold and the CV-selected F1 threshold. |
| `output/metrics/confusion_matrices.csv` | Validation TN, FP, FN, and TP at each model’s CV-selected F1 threshold. |
| `output/metrics/pr_recall_targets.csv` | Precision and thresholds observed at recall of at least 60% and 80% on validation. |
| `output/metrics/` | Also includes the grid searches, error analysis, group overlap, subgroup training, CustomerId comparison, and calibration tables. |
| `output/plots/` | Target distribution, model confusion matrices, ROC and precision–recall curves, and the calibration comparison. |

The `reported/` directory contains the metrics and figures from a full terminal run of `python main.py`. The exploratory tables and figures are from the same run as the model comparison. The unlabeled test set is used to generate predictions. All reported performance scores are from labeled data.

## Method

- The pipeline standardizes six numeric features and one-hot encodes the four categorical or binary features. The prediction pipeline excludes `id`, `CustomerId`, and `Surname`. The output joins probabilities to the original `id` order.
- Logistic Regression, Random Forest, and HistGradientBoosting share the same validation split. Grid searches use three stratified training folds and mean ROC-AUC. The final model is selected by validation ROC-AUC.
- Each candidate uses pooled out-of-fold training probabilities to choose a single F1-maximizing threshold. Validation scores at that threshold are reported alongside the 0.5 reference. The recall markers on the PR plot illustrate operating points observed on validation.
- After selection, the pipeline is cloned and refit on all labeled rows before producing the test probabilities. The predicted probabilities come directly from the selected model.

## Validation results

Each F1 value below uses that model’s CV-selected threshold. [ROC curves](reported/plots/roc_curves.png) · [Precision–recall curves](reported/plots/pr_curves.png) · [Selected confusion matrix](reported/plots/cm_hist_gradient_boosting.png)

| Candidate | ROC-AUC | Average precision | Log loss | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8145 | 0.5800 | 0.3990 | 0.5738 |
| Random Forest, minimum leaf size 5 | 0.8820 | 0.7110 | 0.3300 | 0.6555 |
| Random Forest, minimum leaf size 20 | 0.8852 | 0.7105 | 0.3289 | 0.6573 |
| **HistGradientBoosting, default** | **0.8897** | **0.7297** | **0.3195** | **0.6657** |
| HistGradientBoosting, max leaves 15, minimum leaf size 100 | 0.8897 | 0.7286 | 0.3198 | 0.6635 |

For the selected model, lowering the threshold from 0.5 to the OOF-selected threshold of approximately 0.342 raised validation recall from 55.4% to 67.2% and reduced precision from 74.7% to 66.0%. The raw model achieved about 71.7% precision at 60% recall and 53.6% precision at 80% recall.

## Exploratory checks

- **Customer ID.** Adding a target-encoded `CustomerId` changed validation AUC from 0.8897 to 0.8896 on the row split and from 0.8886 to 0.8887 on one ID-disjoint split. These small, inconsistent differences supported keeping the simpler feature set. The target encoder uses a fixed seed for its internal folds.
- **Error analysis and subgroup retraining.** At the selected threshold, ages 40 and under accounted for 1,626 of 2,292 false negatives. Retraining on the union of ages 40 and under, customers with two products, and active members produced the same HistGradientBoosting AUC to four decimals (0.8498) on a shared validation subset. The analysis was exploratory and conducted after inspecting the validation errors.
- **Calibration.** Sigmoid calibration changed validation log loss from 0.319470 to 0.319411 and Brier score from 0.097978 to 0.097980. The probability output uses the raw model given the negligible difference.
