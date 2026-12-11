# %% [markdown]
# # Parkinson’s Disease Detection — Final Model Comparison
# 
# Compare the unchanged progress-report SVM, a majority-class baseline, Random Forest, and k-NN on the same participant-separated folds.
# 
# **Run:** Select the working Python environment and run all cells from top to bottom. Launch from the course workspace, repo root, or `model` folder. Saved acoustic data must be available at `db/segment_features.csv`. Audio extraction is not required.
# 
# Results go to `model/results/final_comparison`; progress-report outputs are preserved. All model settings below are fixed initial comparisons, not tuned choices. Nested tuning, feature ablation, and permutation importance remain next steps. Comparing these models on the existing folds is exploratory; repeatedly selecting settings on these same scores would bias the evaluation.
# 

# %% [markdown]
# ## 1. Setup
# Import the required libraries and set a fixed random seed. Use a Python environment with the project dependencies and select that environment as the notebook kernel.
# 

# %%
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
)

# Using the same seed for reproducible experiments.
SEED = 42
np.random.seed(SEED)

# Change this path if the project is moved to another computer.
# Finding the repo from the notebook folder, repo root, or course workspace.
START_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
REPO_DIR = next((
    candidate
    for parent in [START_DIR, *START_DIR.parents]
    for candidate in [parent, parent / "pd-speech-detection", parent / "Project" / "pd-speech-detection"]
    if (candidate / "db" / "segment_features.csv").is_file()
    and (candidate / "preprocessing").is_dir()
), None)
if REPO_DIR is None:
    raise FileNotFoundError("Open the course workspace or repo folder and ensure db/segment_features.csv is present.")
DATA_FOLDER = REPO_DIR / "db"
DATA_FILE = os.path.join(DATA_FOLDER, "segment_features.csv")

# Acoustic measurements used as model inputs.
FEATURE_COLUMNS = ["CPPS","HNR","Shimmer (local)", "Shimmer (local_dB)", "LTAS Slope", "LTAS Tilt", "Median Pitch", "Mean Pitch", "Standard Deviation", 
                "Minimum Pitch", "Maximum Pitch", "Number of Pulses", "Number of Periods", "Mean Period", "Standard Deviation of Period", 
                "Fraction of Locally Unvoiced Frames", "Number of Voice Breaks", "Degree of Voice Breaks", "Jitter (local, absolute)",
                "Jitter (rap)", "Jitter (ppq5)", "Jitter (ddp)", "Shimmer (apq3)", "Shimmer (apq5)", "Shimmer (apq11)", "Shimmer (dda)",
                "Mean autocorrelation", "Mean noise-to-harmonics ratio", "Mean of the Points", "Mean of the Curve", "Formant-1 Mean", "Formant-2 Mean",
                "Formant-3 Mean", "Formant-1 Standard Deviation", "Formant-2 Standard Deviation", "Formant-3 Standard Deviation", "Minimum Intensity",
                "Maximum Intensity", "Range of Intensity", "Mean Intensity", "Intensity Standard Deviation"]
TARGET_COLUMN = "PD"                 # 0 = healthy control, 1 = Parkinson's disease
GROUP_COLUMN = "participant_id"      # Keeps each participant within one fold.

print("Setup ready. Python:", sys.version.split()[0])
print("Random seed:", SEED)


# %% [markdown]
# ## 2. Load the extracted features
# Load `segment_features.csv` 
# Display the first few rows, column names, data types, and shape. These are saved acoustic measurements; rerunning Praat is not required.
# 
# 

# %%
# Loading the previously extracted acoustic features.
df = pd.read_csv(DATA_FILE)
df = df.drop(columns=["Jitter (local)"])  #no jitter local

# Checking that the expected columns are present.
required_columns = [GROUP_COLUMN, "task", "segment_id", TARGET_COLUMN] + FEATURE_COLUMNS
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Inspecting the data before cleaning or standardization.
print("Loaded:", DATA_FILE)
print("Shape (segments, columns):", df.shape)
print("Unique participants:", df[GROUP_COLUMN].nunique())
print("Columns:", df.columns.tolist())
display(df.head())


print("\nSegments by class (0 = HC, 1 = PD):")
print(df[TARGET_COLUMN].value_counts().sort_index())


# %% [markdown]
# ## 3. Check and clean the data
# Keep `df` unchanged and create an unscaled copy named `clean_df`.
# 
# - Check identifiers, labels, recording tasks, and label consistency within each participant.
# - Remove rows with missing, non-numeric, or infinite acoustic measurements; retain valid zeros and negative values.
# - Remove exact duplicate records. Stop for review if a segment identifier has conflicting records.
# - Summarize class balance, recording availability, and feature distributions.
# 
# Outliers are retained for inspection. Do not use full-dataset plots to select features or tune models. Scaling and any learned preprocessing belong inside the training folds.
# 
# **Feature units:** CPPS, HNR, local shimmer in dB, and the two LTAS band contrasts are in dB. Local shimmer is stored as a fraction (multiply by 100 only when reporting percentages). The column labelled LTAS tilt is a band-energy contrast on a trend fitted over 600–4,000 Hz.
# 

# %%
def preprocess(data):
    # Working on a copy so that the original DataFrame is preserved.
    clean = data.copy()
    segment_columns = [GROUP_COLUMN, "task", "segment_id"]

    # Missing or invalid identifiers/labels require investigation, not guessing.
    for column in [GROUP_COLUMN, "segment_id"]:
        values = pd.to_numeric(clean[column], errors="coerce")
        valid = np.isfinite(values) & (values >= 0) & (values % 1 == 0)
        if not valid.all():
            raise ValueError(f"Invalid or missing identifiers in {column}.")
        clean.loc[:, column] = values.astype(int)

    if not clean[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("PD labels must be 0 (HC) or 1 (PD), with no missing labels.")
    if not clean["task"].isin(["RT", "SD"]).all():
        raise ValueError("Recording tasks must be RT or SD, with no missing tasks.")
    clean.loc[:, TARGET_COLUMN] = clean[TARGET_COLUMN].astype(int)

    # Every participant must have the same diagnosis across all their segments.
    labels_per_participant = clean.groupby(GROUP_COLUMN)[TARGET_COLUMN].nunique()
    if (labels_per_participant > 1).any():
        raise ValueError("A participant has conflicting PD labels; inspect the source data.")

    # Converting unexpected non-numeric feature values to NaN for detection.
    clean.loc[:, FEATURE_COLUMNS] = clean[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    clean = clean.astype({feature: float for feature in FEATURE_COLUMNS})
    invalid_counts = (~np.isfinite(clean[FEATURE_COLUMNS])).sum()
    print("Invalid measurements per feature:")
    display(invalid_counts.rename("invalid_count").to_frame())

    # Removing exact copies, while flagging conflicting records for the same segment.
    before_duplicates = len(clean)
    clean = clean.drop_duplicates().copy()
    duplicate_count = before_duplicates - len(clean)
    if clean.duplicated(subset=segment_columns).any():
        raise ValueError("Conflicting records share a segment ID; inspect before proceeding.")

    # Removing rows with invalid features using one shared mask for all columns.
    valid_rows = np.isfinite(clean[FEATURE_COLUMNS]).all(axis=1)
    invalid_count = int((~valid_rows).sum())
    clean = clean.loc[valid_rows].reset_index(drop=True)
    if clean.empty:
        raise ValueError("No valid segments remain after cleaning.")
    if clean[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Both PD and HC must remain after cleaning.")

    print("Original segments:", len(data))
    print("Removed exact duplicate records:", duplicate_count)
    print("Removed segments with invalid features:", invalid_count)
    print("Remaining segments:", len(clean))
    print("Remaining participants:", clean[GROUP_COLUMN].nunique())
    return clean


clean_df = preprocess(df)


# %%
# Summarizing class balance at segment and participant levels.
class_names = {0: "HC", 1: "PD"}
participants = clean_df[[GROUP_COLUMN, TARGET_COLUMN]].drop_duplicates()
class_summary = pd.DataFrame({
    "participants": participants[TARGET_COLUMN].value_counts(),
    "segments": clean_df[TARGET_COLUMN].value_counts(),
}).sort_index().rename(index=class_names)
class_summary.loc[:, "segment_percent"] = (100 * class_summary["segments"] / len(clean_df)).round(1)
display(class_summary)

# A missing task is not a missing feature value; keep the participant's available data.
print("Segments per participant and recording task:")
recording_counts = pd.crosstab(clean_df[GROUP_COLUMN], clean_df["task"])
recording_counts = recording_counts.reindex(columns=["RT", "SD"], fill_value=0)
display(recording_counts)
print("Participants without retained segments for a task:")
display(recording_counts.eq(0).sum().rename("participant_count").to_frame())

print("Acoustic feature summary (unscaled; outliers retained):")
display(clean_df[FEATURE_COLUMNS].describe().T)


# %%
# Inspecting feature distributions without removing unusual observations.
#feature_units = ["dB", "dB", "fraction", "dB", "dB", "dB"]
fig, axes = plt.subplots(6, 7, figsize=(14, 8))
for ax, feature in zip(axes.flat, FEATURE_COLUMNS):
    ax.hist(clean_df[feature], bins=25, edgecolor="white")
    ax.set_title(feature)
    ax.set_xlabel("Value")
fig.suptitle("Unscaled acoustic feature distributions — all retained segments")
plt.tight_layout()
plt.show()

# Checking potentially redundant measurements; this does not select features.
print("Feature correlations (descriptive only):")
display(clean_df[FEATURE_COLUMNS].corr().round(2))


# %% [markdown]
# ## 4. Define model inputs, labels, and participant groups
# Initially use these six acoustic features:
# - CPPS
# - HNR
# - Shimmer (local)
# - Shimmer (local_dB)
# - LTAS Slope
# - LTAS Tilt
# 
# Define `X` as the acoustic features, `y` as `PD` (0 = HC, 1 = PD), and `groups` as `participant_id`. Keep `task` and `segment_id` as metadata; exclude them and participant IDs from model inputs.
# 

# %%
# Using the six acoustic features listed in FEATURE_COLUMNS in the setup cell.
# Selecting columns without changing the order of the cleaned rows.
X = clean_df[FEATURE_COLUMNS].copy()
y = clean_df[TARGET_COLUMN].astype(int).copy()
groups = clean_df[GROUP_COLUMN].copy()

# Keeping identifiers separately for tracing predictions and grouping participants.
# These columns will not be passed to the classifier as features.
metadata = clean_df[[GROUP_COLUMN, "task", "segment_id"]].copy()

# Confirming that every feature row matches its label, participant, and metadata.
assert len(X) == len(y) == len(groups) == len(metadata)
assert X.index.equals(y.index), "Feature rows and labels are not aligned."
assert X.index.equals(groups.index), "Feature rows and participant groups are not aligned."
assert X.index.equals(metadata.index), "Feature rows and metadata are not aligned."
assert X.shape[1] == 41, "Expected exactly six acoustic features."
assert not set(metadata.columns).intersection(X.columns), "Metadata must not be model inputs."
assert TARGET_COLUMN not in X.columns, "The target must not be a model input."

print("X shape (segments, features):", X.shape)
print("y shape (labels):", y.shape)
print("groups shape:", groups.shape)
print("Unique participants:", groups.nunique())
print("Labels: 0 = HC, 1 = PD")
print("Row alignment checks passed. Features are still unscaled.")

# Previewing corresponding metadata, labels, and measurements together.
display(pd.concat([metadata, y, X], axis=1).head())


# %% [markdown]
# ## 5. Define participant-separated evaluation
# Using the five-fold `StratifiedGroupKFold` with a fixed seed and approximate segment level class balance. Reusing the same folds for the baseline, SVM, Random Forest, and k-NN.
# 
# All RT and SD segments from a participant stay together. we check that train/validation participants do not overlap, both classes occur in every split, and every segment is validated exactly once. These are preliminary cross-validation results, not an independent final test.
# 

# %%
# Creating the same reproducible folds for every model.
N_SPLITS = 5
cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
folds = list(cv.split(X, y, groups=groups))

fold_rows = []
validation_counts = np.zeros(len(X), dtype=int)
fold_ids = np.full(len(X), -1, dtype=int)
for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):
    train_participants = set(groups.iloc[train_idx])
    val_participants = set(groups.iloc[val_idx])
    assert train_participants.isdisjoint(val_participants), "Participant leakage detected."
    assert set(y.iloc[train_idx]) == {0, 1}, "Training fold is missing a class."
    assert set(y.iloc[val_idx]) == {0, 1}, "Validation fold is missing a class."
    assert len(set(train_idx).intersection(val_idx)) == 0
    assert len(train_idx) + len(val_idx) == len(X)
    validation_counts[val_idx] += 1
    fold_ids[val_idx] = fold_number
    fold_rows.append({
        "fold": fold_number,
        "train_participants": len(train_participants),
        "validation_participants": len(val_participants),
        "train_segments": len(train_idx),
        "validation_segments": len(val_idx),
        "train_PD_percent": 100 * y.iloc[train_idx].mean(),
        "validation_HC": int((y.iloc[val_idx] == 0).sum()),
        "validation_PD": int((y.iloc[val_idx] == 1).sum()),
        "validation_PD_percent": 100 * y.iloc[val_idx].mean(),
    })

assert np.all(validation_counts == 1), "Each segment must be validated exactly once."
fold_summary = pd.DataFrame(fold_rows)
display(fold_summary.round(2))
print("All five folds have both classes and no participant overlap.")
print("Every segment appears in exactly one validation fold.")


# %% [markdown]
# ## 6. Model preprocessing
# The original SVM and k-NN use training-fold standardization; Random Forest uses the unscaled features. Every model uses the same six inputs and outer folds.
# 
# Fixed settings: SVM RBF, C=1, gamma="scale"; Random Forest 200 trees, Gini criterion, sqrt feature sampling, seed 42; k-NN 5 neighbours, uniform weighting, Euclidean distance. We have not tuned these settings.
# 

# %%
# Defining the pipeline here; fitting happens separately within each fold.
svm_pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight=None,
        probability=False,
        tol=0.001,
    )),
])
print(svm_pipeline)


# %% [markdown]
# ## Training the majority-class baseline
# The baseline predicts the most frequent segment label in each training fold. We use the same evaluation function and folds for both models.
# 
# Store one out-of-fold prediction per segment. Precision, recall, and F1 treat PD as the positive class; when a model never predicts PD, report precision as zero rather than leaving it undefined.
# 

# %%
def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_PD": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_PD": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1_PD": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def evaluate_model(estimator, X, y, folds):
    fold_metrics = []
    predictions = np.full(len(y), -1, dtype=int)
    fitted_models = []
    for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):
        # A fresh model also gives the SVM a fresh, training-only scaler.
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        if isinstance(model, Pipeline) and "svm" in model.named_steps:
            assert model.named_steps["svm"].fit_status_ == 0, "SVM did not converge."
        predicted = model.predict(X.iloc[val_idx])
        predictions[val_idx] = predicted
        fold_metrics.append({
            "fold": fold_number,
            **calculate_metrics(y.iloc[val_idx], predicted),
        })
        fitted_models.append(model)
    assert np.isin(predictions, [0, 1]).all(), "Missing out-of-fold predictions."
    return pd.DataFrame(fold_metrics), predictions, fitted_models


baseline = DummyClassifier(strategy="most_frequent")
baseline_metrics, baseline_predictions, baseline_models = evaluate_model(baseline, X, y, folds)
print("Majority-class baseline: segment-level validation metrics per fold")
display(baseline_metrics.round(3))


# %% [markdown]
# ## Train the classification models
# ### Support Vector Machine (SVM) 
# Training the fixed SVM pipeline on the same folds as the baseline. The validation segments belong to participants excluded from that fold's training data.
# 

# %%
svm_metrics, svm_predictions, svm_models = evaluate_model(svm_pipeline, X, y, folds)
print("SVM: segment-level validation metrics per fold")
display(svm_metrics.round(3))
print("All five SVM fits converged.")


# %% [markdown]
# ### 8.2 Random Forest
# Fit an ensemble of 200 bootstrapped decision trees with Gini impurity and majority-vote predictions. Scaling is unnecessary for these tree splits. This is a fixed initial model, with no class weighting or tuning.
# 

# %%
rf_model = RandomForestClassifier(
    n_estimators=200,
    criterion="gini",
    max_features="sqrt",
    class_weight=None,
    random_state=SEED,
    n_jobs=1,
)
rf_metrics, rf_predictions, rf_models = evaluate_model(rf_model, X, y, folds)
print("Random Forest: held-out segment metrics per fold")
display(rf_metrics.round(3))


# %% [markdown]
# ### 8.3 k-Nearest Neighbours (k-NN)
# Standardize within each training fold and classify using the majority label of the five nearest training segments, with Euclidean distance and equal neighbour weights. k-NN stores training examples rather than optimizing a loss through an iterative solver.
# 

# %%
knn_pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5, weights="uniform", p=2)),
])
knn_metrics, knn_predictions, knn_models = evaluate_model(knn_pipeline, X, y, folds)
print("k-NN: held-out segment metrics per fold")
display(knn_metrics.round(3))

# One registry drives reporting and saving, so no model is omitted.
model_results = {
    "Majority baseline": (baseline_metrics, baseline_predictions, baseline_models),
    "SVM (RBF)": (svm_metrics, svm_predictions, svm_models),
    "Random Forest": (rf_metrics, rf_predictions, rf_models),
    "k-NN": (knn_metrics, knn_predictions, knn_models),
}


# %% [markdown]
# ## 9. Compare the four models
# Report segment-level means and sample standard deviations across five participant-separated folds. Pooled results combine each segment’s held-out prediction once. Larger recordings contribute more to pooled scores; participant-level results follow below. Fold standard deviations are not confidence intervals.
# 
# These are exploratory comparisons on the same small dataset, not external validation. Scores need not improve just because another model was added.
# 

# %%
metric_columns = [column for column in svm_metrics.columns if column != "fold"]
summary_rows = []
pooled_rows = []
for name, (scores, predictions, fitted_models) in model_results.items():
    row = {"model": name}
    for metric in metric_columns:
        row[f"{metric}_mean"] = scores[metric].mean()
        row[f"{metric}_std"] = scores[metric].std(ddof=1)
    summary_rows.append(row)
    pooled_rows.append({"model": name, **calculate_metrics(y, predictions)})
cv_summary = pd.DataFrame(summary_rows).set_index("model")
pooled_results = pd.DataFrame(pooled_rows).set_index("model")
print("Five-fold segment-level means and standard deviations:")
display(cv_summary.round(3))
print("Pooled out-of-fold segment-level results:")
display(pooled_results.round(3))

fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for ax, (name, (_, predictions, _)) in zip(axes.flat, model_results.items()):
    matrix = confusion_matrix(y, predictions, labels=[0, 1])
    ConfusionMatrixDisplay(matrix, display_labels=["HC (0)", "PD (1)"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(name)
fig.suptitle("Held-out segment predictions — identical participant-separated folds")
plt.tight_layout()
confusion_figure = fig
plt.show()


# %% [markdown]
# ## 10. Feature importance — still to implement
# All six features are retained. We have not yet performed feature selection or held-out permutation importance. The exploratory comparisons below do not establish which acoustic features contribute most to prediction.
# 

# %%
# TODO: Estimate and visualize feature contributions on held-out data.
# TODO: Discuss consistency across folds and possible redundancy.


# %% [markdown]
# ## 11. Optional improvements after the initial comparison
# Consider limited hyperparameter tuning, feature-selection experiments, or RT-versus-SD comparisons. Any tuning or feature-subset selection must use inner participant-grouped validation, keeping the outer evaluation folds separate.
# 

# %%
# TODO (later): Define a small set of justified improvement experiments.
# TODO (later): Use nested participant-grouped validation if tuning settings.


# %% [markdown]
# ## 12. Save final-comparison outputs
# Save these experiments separately from `svm_progress_report`, including model settings and a fingerprint of the input CSV. Per-participant votes and task-specific errors below use held-out predictions from models trained on both RT and SD; they are not experiments with separately trained RT-only and SD-only models.
# 

# %%
import json
import hashlib
import sklearn

RESULTS_FOLDER = REPO_DIR / "model" / "results" / "final_comparison"
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
fold_summary.to_csv(RESULTS_FOLDER / "fold_summary.csv", index=False)
cv_summary.to_csv(RESULTS_FOLDER / "cv_summary.csv")
pooled_results.to_csv(RESULTS_FOLDER / "pooled_metrics.csv")
all_fold_metrics = pd.concat([
    scores.assign(model=name) for name, (scores, _, _) in model_results.items()
], ignore_index=True)
all_fold_metrics.to_csv(RESULTS_FOLDER / "all_fold_metrics.csv", index=False)
prediction_rows = metadata.assign(true_PD=y.to_numpy(), validation_fold=fold_ids)
prediction_names = {"Majority baseline": "baseline_prediction", "SVM (RBF)": "svm_prediction",
                    "Random Forest": "rf_prediction", "k-NN": "knn_prediction"}
for name, (_, predictions, _) in model_results.items():
    prediction_rows = prediction_rows.assign(**{prediction_names[name]: predictions})
prediction_rows.to_csv(RESULTS_FOLDER / "out_of_fold_predictions.csv", index=False)
confusion_figure.savefig(RESULTS_FOLDER / "confusion_matrices.png", dpi=180, bbox_inches="tight")

settings = {
    "seed": SEED, "features": FEATURE_COLUMNS, "segments": len(X),
    "participants": int(groups.nunique()),
    "input_sha256": hashlib.sha256(Path(DATA_FILE).read_bytes()).hexdigest(),
    "evaluation": "5-fold StratifiedGroupKFold; fixed initial settings; no tuning or independent test",
    "svm": svm_pipeline.named_steps["svm"].get_params(),
    "random_forest": rf_model.get_params(),
    "knn": knn_pipeline.named_steps["knn"].get_params(),
    "standardization": "Training-fold StandardScaler for SVM and k-NN; no scaling for Random Forest",
    "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                 "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
}
(RESULTS_FOLDER / "run_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
print("Saved final-comparison results to:", RESULTS_FOLDER)


# %% [markdown]
# ## 13. Participant-level and task-level error analysis
# Aggregate each participant’s held-out segment predictions by majority vote. A 50/50 tie predicts PD, matching the progress report’s rule. Each participant contributes one prediction here, independent of recording length.
# 
# Also break segment errors down by RT versus SD. This evaluates the mixed-task trained models on each task; it does not train separate task-specific models.
# 

# %%
participant_rows = []
participant_metric_rows = []
task_rows = []
for name, prediction_column in prediction_names.items():
    participant = prediction_rows.groupby("participant_id").agg(
        true_PD=("true_PD", "first"),
        validation_fold=("validation_fold", "first"),
        segments=(prediction_column, "size"),
        fraction_predicted_PD=(prediction_column, "mean"),
    ).reset_index()
    participant = participant.assign(
        predicted_PD=(participant["fraction_predicted_PD"] >= 0.5).astype(int),
        model=name,
    )
    participant_rows.append(participant)
    participant_metric_rows.append({
        "model": name,
        **calculate_metrics(participant["true_PD"], participant["predicted_PD"]),
    })
    for task, task_data in prediction_rows.groupby("task"):
        matrix = confusion_matrix(task_data["true_PD"], task_data[prediction_column], labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        task_rows.append({
            "model": name, "task": task, "segments": len(task_data),
            **calculate_metrics(task_data["true_PD"], task_data[prediction_column]),
            "specificity_HC": tn / (tn + fp),
            "false_positives": int(fp), "false_negatives": int(fn),
        })
participant_predictions = pd.concat(participant_rows, ignore_index=True)
participant_results = pd.DataFrame(participant_metric_rows).set_index("model")
task_results = pd.DataFrame(task_rows)
print("Pooled participant-level results (majority vote; ties predict PD):")
display(participant_results.round(3))
print("Task-specific segment results from the mixed-task models:")
display(task_results.round(3))
participant_predictions.to_csv(RESULTS_FOLDER / "participant_predictions.csv", index=False)
participant_results.to_csv(RESULTS_FOLDER / "participant_metrics.csv")
task_results.to_csv(RESULTS_FOLDER / "task_metrics.csv", index=False)



