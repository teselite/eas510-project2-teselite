import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

ENGAGEMENT_FEATURES = [
    "like_rate",
    "dislike_rate",
    "comment_rate",
    "like_to_dislike",
]

METADATA_NUM_FEATURES = [
    "title_len",
    "title_caps_ratio",
    "tag_count",
    "desc_len",
    "publish_hour",
    "publish_dayofweek",
    "comments_disabled",
    "ratings_disabled",
]

CAT_FEATURES = ["category_id"]


def load_and_clean(data_path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(data_path)
    raw_rows = len(df)

    df = df.dropna(
        subset=["video_id", "views", "likes", "dislikes", "comment_count", "publish_time"]
    )
    df = df[df["views"] > 0].copy()

    # Capture peak views across trending appearances, then keep earliest snapshot per video_id
    peak_views = df.groupby("video_id")["views"].max().rename("peak_views")
    df = df.sort_values("trending_date").drop_duplicates(subset=["video_id"], keep="first")
    df = df.merge(peak_views, on="video_id", how="left")

    df["title"] = df["title"].fillna("")
    df["tags"] = df["tags"].fillna("")
    df["description"] = df["description"].fillna("")

    stats = {
        "raw_rows": int(raw_rows),
        "cleaned_unique_videos": int(len(df)),
    }
    return df, stats


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    pub_dt = pd.to_datetime(df["publish_time"], errors="coerce", utc=True)

    X = pd.DataFrame(index=df.index)
    X["like_rate"] = df["likes"] / df["views"]
    X["dislike_rate"] = df["dislikes"] / df["views"]
    X["comment_rate"] = df["comment_count"] / df["views"]
    X["like_to_dislike"] = df["likes"] / (df["dislikes"] + 1.0)
    X["title_len"] = df["title"].str.len()
    X["title_caps_ratio"] = df["title"].apply(
        lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1)
    )
    X["tag_count"] = df["tags"].apply(
        lambda s: 0 if s == "[none]" or s == "" else len(s.split("|"))
    )
    X["desc_len"] = df["description"].str.len()
    X["publish_hour"] = pub_dt.dt.hour.fillna(12).astype(int)
    X["publish_dayofweek"] = pub_dt.dt.dayofweek.fillna(0).astype(int)
    X["comments_disabled"] = df["comments_disabled"].astype(int)
    X["ratings_disabled"] = df["ratings_disabled"].astype(int)
    X["category_id"] = df["category_id"].astype(str)
    return X


def make_preprocessor(num_cols: list[str], cat_cols: list[str], scale_num: bool) -> ColumnTransformer:
    num_transformer = StandardScaler() if scale_num else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def eval_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def find_best_f1_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> float:
    best_t, best_f1 = 0.50, -1.0
    for t in np.linspace(0.15, 0.85, 71):
        score = f1_score(y_true, (oof_probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def save_plots(
    results_dir: Path,
    mode: str,
    comparison_df: pd.DataFrame,
    roc_data: dict,
    pr_data: dict,
    y_test: np.ndarray,
    baseline_cm: list,
    best_name: str,
    best_cm: list,
    feat_imp_df: pd.DataFrame,
) -> None:
    # 1. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics_to_plot = ["precision", "recall", "f1_score", "roc_auc"]
    labels = ["Precision", "Recall", "F1 Score", "ROC AUC"]
    x = np.arange(len(comparison_df))
    width = 0.19
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]

    for i, (col, lbl, clr) in enumerate(zip(metrics_to_plot, labels, colors)):
        ax.bar(x + (i - 1.5) * width, comparison_df[col], width, label=lbl, color=clr)

    ax.set_ylabel("Score (Higher is Better)")
    ax.set_title(f"Test Set Performance Comparison ({mode.capitalize()} Dataset)")
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["model"], rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    plt.tight_layout()
    plt.savefig(results_dir / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 2. ROC and Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_title(f"ROC Curves ({mode.capitalize()} Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(alpha=0.3)

    baseline_pos = float(np.mean(y_test))
    for name, (rec, prec, ap_val) in pr_data.items():
        axes[1].plot(rec, prec, lw=1.8, label=f"{name} (AP={ap_val:.3f})")
    axes[1].axhline(baseline_pos, color="k", linestyle="--", lw=1, alpha=0.6, label=f"No-Skill ({baseline_pos:.2f})")
    axes[1].set_title(f"Precision-Recall Curves ({mode.capitalize()} Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "roc_pr_curves.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 3. Side-by-Side Confusion Matrices (Baseline vs Best Model)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, cm, title in [
        (axes[0], np.array(baseline_cm), "Baseline: Logistic Regression"),
        (axes[1], np.array(best_cm), f"Best Model: {best_name}"),
    ]:
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Standard (0)", "Amplified (1)"])
        ax.set_yticklabels(["Standard (0)", "Amplified (1)"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax.text(
                    c, r, f"{cm[r, c]}",
                    ha="center", va="center",
                    color="white" if cm[r, c] > thresh else "black",
                    fontsize=12, fontweight="bold",
                )
    plt.tight_layout()
    plt.savefig(results_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 4. Permutation Feature Importance (Top Features)
    top_imp = feat_imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(top_imp["feature"], top_imp["importance_mean"], xerr=top_imp["importance_std"], color="#4C78A8", alpha=0.9)
    ax.set_xlabel("Mean Decrease in ROC AUC (Permutation Importance)")
    ax.set_title(f"Top Feature Importances — {best_name} ({mode.capitalize()} Test Set)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(results_dir / "feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close()


def run_experiments(data_path: Path, results_dir: Path, mode: str) -> dict:
    start_time = time.time()
    results_dir.mkdir(parents=True, exist_ok=True)

    df, data_stats = load_and_clean(data_path)
    X_all = build_feature_table(df)

    # Initial stratification proxy on peak_views quantile, then compute exact threshold on TRAIN ONLY
    strat_proxy = (df["peak_views"] >= df["peak_views"].quantile(config.AMPLIFIED_QUANTILE)).astype(int)
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=strat_proxy,
    )

    train_threshold = float(df.loc[train_idx, "peak_views"].quantile(config.AMPLIFIED_QUANTILE))
    y_train = (df.loc[train_idx, "peak_views"] >= train_threshold).astype(int).values
    y_test = (df.loc[test_idx, "peak_views"] >= train_threshold).astype(int).values

    X_train_full = X_all.loc[train_idx].copy()
    X_test_full = X_all.loc[test_idx].copy()

    all_num_cols = ENGAGEMENT_FEATURES + METADATA_NUM_FEATURES
    meta_only_cols = METADATA_NUM_FEATURES

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)

    model_specs = [
        (
            "LogReg (Baseline)",
            all_num_cols,
            True,
            LogisticRegression(**config.LOGREG_PARAMS),
        ),
        (
            "LogReg (Metadata Only)",
            meta_only_cols,
            True,
            LogisticRegression(**config.LOGREG_PARAMS),
        ),
        (
            "Random Forest",
            all_num_cols,
            False,
            RandomForestClassifier(**config.RF_PARAMS),
        ),
        (
            "Gradient Boosting",
            all_num_cols,
            False,
            GradientBoostingClassifier(**config.GB_PARAMS),
        ),
    ]

    summary_rows = []
    fitted_pipelines = {}
    oof_probs_map = {}
    test_probs_map = {}
    roc_data = {}
    pr_data = {}

    for name, num_cols, scale_num, clf in model_specs:
        cols_used = num_cols + CAT_FEATURES
        pipe = Pipeline(
            steps=[
                ("prep", make_preprocessor(num_cols, CAT_FEATURES, scale_num)),
                ("clf", clf),
            ]
        )

        # Out-of-fold CV predictions strictly on training data
        oof_prob = cross_val_predict(
            pipe, X_train_full[cols_used], y_train, cv=cv, method="predict_proba"
        )[:, 1]
        cv_metrics = eval_predictions(y_train, oof_prob, threshold=0.50)

        # Fit on full training split, evaluate once on held-out test set
        pipe.fit(X_train_full[cols_used], y_train)
        test_prob = pipe.predict_proba(X_test_full[cols_used])[:, 1]
        test_metrics = eval_predictions(y_test, test_prob, threshold=0.50)

        fitted_pipelines[name] = (pipe, cols_used)
        oof_probs_map[name] = oof_prob
        test_probs_map[name] = test_prob

        fpr, tpr, _ = roc_curve(y_test, test_prob)
        prec_c, rec_c, _ = precision_recall_curve(y_test, test_prob)
        roc_data[name] = (fpr, tpr, test_metrics["roc_auc"])
        pr_data[name] = (rec_c, prec_c, test_metrics["pr_auc"])

        summary_rows.append(
            {
                "model": name,
                "cv_f1": cv_metrics["f1_score"],
                "cv_roc_auc": cv_metrics["roc_auc"],
                "threshold": test_metrics["threshold"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1_score": test_metrics["f1_score"],
                "roc_auc": test_metrics["roc_auc"],
                "pr_auc": test_metrics["pr_auc"],
                "confusion_matrix": test_metrics["confusion_matrix"],
            }
        )

    # Select best model by CV ROC AUC and tune its decision threshold strictly on OOF CV predictions
    best_cv_row = max(summary_rows, key=lambda r: r["cv_roc_auc"])
    best_base_name = best_cv_row["model"]
    tuned_thresh = find_best_f1_threshold(y_train, oof_probs_map[best_base_name])
    tuned_cv = eval_predictions(y_train, oof_probs_map[best_base_name], threshold=tuned_thresh)
    tuned_test = eval_predictions(y_test, test_probs_map[best_base_name], threshold=tuned_thresh)

    tuned_name = f"{best_base_name} (Tuned)"
    summary_rows.append(
        {
            "model": tuned_name,
            "cv_f1": tuned_cv["f1_score"],
            "cv_roc_auc": tuned_cv["roc_auc"],
            "threshold": tuned_test["threshold"],
            "precision": tuned_test["precision"],
            "recall": tuned_test["recall"],
            "f1_score": tuned_test["f1_score"],
            "roc_auc": tuned_test["roc_auc"],
            "pr_auc": tuned_test["pr_auc"],
            "confusion_matrix": tuned_test["confusion_matrix"],
        }
    )

    comparison_df = pd.DataFrame(summary_rows)
    comparison_df.drop(columns=["confusion_matrix"]).to_csv(
        results_dir / "model_comparison.csv", index=False
    )

    # Permutation Feature Importance on best base pipeline
    best_pipe, best_cols = fitted_pipelines[best_base_name]
    perm = permutation_importance(
        best_pipe,
        X_test_full[best_cols],
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    feat_imp_df = pd.DataFrame(
        {
            "feature": best_cols,
            "importance_mean": np.round(perm.importances_mean, 5),
            "importance_std": np.round(perm.importances_std, 5),
        }
    ).sort_values("importance_mean", ascending=False)
    feat_imp_df.to_csv(results_dir / "feature_importance.csv", index=False)

    # Error analysis on the tuned best model
    best_pred = (test_probs_map[best_base_name] >= tuned_thresh).astype(int)
    err_df = X_test_full.copy()
    err_df["y_true"] = y_test
    err_df["y_pred"] = best_pred
    err_df["peak_views"] = df.loc[test_idx, "peak_views"].values

    def group_stats(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"count": 0}
        return {
            "count": int(len(sub)),
            "median_peak_views": round(float(sub["peak_views"].median()), 1),
            "mean_like_rate": round(float(sub["like_rate"].mean()), 5),
            "mean_comment_rate": round(float(sub["comment_rate"].mean()), 5),
            "mean_dislike_rate": round(float(sub["dislike_rate"].mean()), 5),
            "mean_tag_count": round(float(sub["tag_count"].mean()), 2),
            "mean_title_len": round(float(sub["title_len"].mean()), 2),
        }

    error_analysis = {
        "true_positives": group_stats(err_df[(err_df["y_true"] == 1) & (err_df["y_pred"] == 1)]),
        "false_positives": group_stats(err_df[(err_df["y_true"] == 0) & (err_df["y_pred"] == 1)]),
        "false_negatives": group_stats(err_df[(err_df["y_true"] == 1) & (err_df["y_pred"] == 0)]),
        "true_negatives": group_stats(err_df[(err_df["y_true"] == 0) & (err_df["y_pred"] == 0)]),
    }

    # Save plots
    baseline_cm = summary_rows[0]["confusion_matrix"]
    best_cm = tuned_test["confusion_matrix"]
    save_plots(
        results_dir=results_dir,
        mode=mode,
        comparison_df=comparison_df,
        roc_data=roc_data,
        pr_data=pr_data,
        y_test=y_test,
        baseline_cm=baseline_cm,
        best_name=tuned_name,
        best_cm=best_cm,
        feat_imp_df=feat_imp_df,
    )

    elapsed = round(time.time() - start_time, 2)
    payload = {
        "mode": mode,
        "dataset": str(data_path),
        "raw_rows": data_stats["raw_rows"],
        "cleaned_unique_videos": data_stats["cleaned_unique_videos"],
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "train_amplified_threshold_views": round(train_threshold, 2),
        "train_positive_rate": round(float(y_train.mean()), 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "best_model_by_cv_auc": best_base_name,
        "cv_tuned_threshold": round(tuned_thresh, 3),
        "runtime_seconds": elapsed,
        "models": summary_rows,
        "top_features": feat_imp_df.head(8).to_dict(orient="records"),
        "error_analysis": error_analysis,
    }

    with open(results_dir / "metrics_summary.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n================ {mode.upper()} RESULTS ({elapsed}s) ================")
    print(f"Raw rows: {data_stats['raw_rows']} | Unique videos: {data_stats['cleaned_unique_videos']}")
    print(f"Train: {len(train_idx)} | Test: {len(test_idx)} | Train Top-20% Cutoff: {train_threshold:,.0f} views")
    print(comparison_df.drop(columns=["confusion_matrix"]).to_string(index=False))
    print("\nTop 6 Features (Permutation Importance on Test ROC AUC):")
    print(feat_imp_df.head(6).to_string(index=False))
    print("\nError Analysis (Best Tuned Model):")
    for k, v in error_analysis.items():
        print(f"  {k}: {v}")
    print(f"Saved outputs to {results_dir}/")
    return payload
