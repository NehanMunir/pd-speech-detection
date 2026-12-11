#!/usr/bin/env python
# coding: utf-8

# In[16]:


# Recovered from origin/analysis-I; analysis of the unchanged progress-report SVM.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display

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

FEATURES = ["CPPS", "HNR", "Shimmer (local)", "Shimmer (local_dB)", "LTAS Slope", "LTAS Tilt"]
OUT = REPO_DIR / "model" / "results" / "yara_analysis"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(REPO_DIR / "db" / "segment_features.csv")
pred = pd.read_csv(REPO_DIR / "model" / "results" / "svm_progress_report" / "out_of_fold_predictions.csv")
print("Acoustic data and saved progress-report predictions:", df.shape, pred.shape)


# In[17]:


df = df.assign(Group=df["PD"].map({0: "HC", 1: "PD"}))
summary = df.groupby("Group")[FEATURES].agg(["mean", "std"]).T.round(3)
display(summary)
summary.to_csv(OUT / "feature_means_by_group.csv")

# Participant-level means avoid letting people with more segments dominate
pm = df.groupby(["participant_id", "Group"])[FEATURES].mean().reset_index()
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, f in zip(axes.flat, FEATURES):
    data = [pm.loc[pm.Group == g, f] for g in ["HC", "PD"]]
    ax.boxplot(data)
    ax.set_xticks([1, 2], ["HC", "PD"])
    ax.set_title(f)
fig.suptitle("Feature distributions by group (one point per participant)")
plt.tight_layout()
fig.savefig(OUT / "feature_boxplots_by_group.png", dpi=180, bbox_inches="tight")
plt.show()

print("Feature correlations:")
display(df[FEATURES].corr().round(2))


# In[18]:


# Majority vote of each participant's segment predictions
part = pred.groupby("participant_id").agg(
    true_PD=("true_PD", "first"),
    segments=("svm_prediction", "size"),
    frac_predicted_PD=("svm_prediction", "mean"),
).reset_index()
part = part.assign(predicted_PD=(part["frac_predicted_PD"] >= 0.5).astype(int))
part = part.assign(correct=part["predicted_PD"] == part["true_PD"])
display(part.round(2))

acc = part["correct"].mean()
tp = ((part.true_PD==1)&(part.predicted_PD==1)).sum()
tn = ((part.true_PD==0)&(part.predicted_PD==0)).sum()
print(f"Participant-level accuracy: {acc:.3f} ({part.correct.sum()}/{len(part)})")
print(f"PD correctly identified: {tp}/{(part.true_PD==1).sum()}")
print(f"HC correctly identified: {tn}/{(part.true_PD==0).sum()}")
part.to_csv(OUT / "participant_level_svm.csv", index=False)


# In[19]:


rows = []
for task, g in pred.groupby("task"):
    rows.append({
        "task": task,
        "segments": len(g),
        "accuracy": (g.svm_prediction == g.true_PD).mean(),
        "recall_PD": ((g.svm_prediction==1)&(g.true_PD==1)).sum() / (g.true_PD==1).sum(),
        "specificity_HC": ((g.svm_prediction==0)&(g.true_PD==0)).sum() / (g.true_PD==0).sum(),
    })
task_res = pd.DataFrame(rows).round(3)
display(task_res)
task_res.to_csv(OUT / "svm_by_task.csv", index=False)

