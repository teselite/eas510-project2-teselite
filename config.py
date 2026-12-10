from pathlib import Path

RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
AMPLIFIED_QUANTILE = 0.80  # Top 20% of peak views (computed strictly on train split)

SAMPLE_DATA_PATH = Path("data/sample/youtube_sample.csv")
FULL_DATA_PATH = Path("data/raw/USvideos.csv")

SAMPLE_RESULTS_DIR = Path("results/sample")
FULL_RESULTS_DIR = Path("results/full")

LOGREG_PARAMS = {
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
}

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

GB_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 4,
    "random_state": RANDOM_SEED,
}
