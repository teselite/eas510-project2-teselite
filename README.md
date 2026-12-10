# Why Aren't You Famous Yet?

**Teslim Carew**  
EAS 510: The Basics of AI — Fall 2026 (Project 2)  
Final Report: [report.md](report.md)

## About This Project
This project looks at whether basic video metadata and early engagement rates can predict if a YouTube video gets heavily amplified by the algorithm. Using the Kaggle US YouTube Trending Video Statistics dataset (`datasnaek/youtube-new`), I labeled the top 20% of videos by peak views as **Amplified (1)** and the rest as **Standard (0)**. To avoid data leakage, I removed raw view, like, dislike, and comment counts from the inputs and compared a balanced Logistic Regression baseline against a Metadata-Only Logistic Regression, Random Forest, Gradient Boosting, and a 5-fold cross-validation-tuned Random Forest.

## Final Results Summary

### Full Dataset (`data/raw/USvideos.csv` — 6,351 unique videos, top-20% cutoff = 1,888,754 views)
| Model | Threshold | Precision | Recall | F1 Score | ROC AUC | PR AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg (Baseline) | 0.50 | 0.3020 | 0.6693 | 0.4162 | 0.7044 | 0.3750 |
| LogReg (Metadata Only) | 0.50 | 0.3020 | 0.6693 | 0.4162 | 0.6995 | 0.3643 |
| Random Forest | 0.50 | 0.3965 | 0.4449 | 0.4193 | 0.7320 | 0.4187 |
| Gradient Boosting | 0.50 | 0.5490 | 0.1102 | 0.1836 | 0.7166 | 0.3938 |
| **Random Forest (Tuned)** | **0.45** | **0.3404** | **0.6299** | **0.4420** | **0.7320** | **0.4187** |

Full-run outputs are saved in [results/full/model_comparison.csv](results/full/model_comparison.csv), [results/full/metrics_summary.json](results/full/metrics_summary.json), [results/full/feature_importance.csv](results/full/feature_importance.csv), and the charts in `results/full/`.

### Bundled Sample (`data/sample/youtube_sample.csv` — 1,974 unique videos, top-20% cutoff = 2,176,154 views)
- **LogReg (Baseline):** Precision = 0.2919 | Recall = 0.5949 | F1 = 0.3917 | ROC AUC = 0.6390 | PR AUC = 0.3173
- **Random Forest (Tuned, t=0.38):** Precision = 0.3000 | Recall = 0.5696 | F1 = 0.3930 | ROC AUC = 0.6682 | PR AUC = 0.3993
- Sample outputs are saved in [results/sample/model_comparison.csv](results/sample/model_comparison.csv), [results/sample/metrics_summary.json](results/sample/metrics_summary.json), and `results/sample/`.

## Environment
- **OS:** macOS (CPU only)
- **Python:** Python 3.11.5
- **Packages:** Pinned in `requirements.txt` (`numpy`, `pandas`, `scikit-learn`, `matplotlib`). No extra system packages, API keys, or GPU are needed.

## How to Run

### 1. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install packages and run on the bundled sample
```bash
python -m pip install -r requirements.txt
python main.py
```

### 3. Run on the full dataset (optional)
1. Download `USvideos.csv` from Kaggle: [Trending YouTube Video Statistics (`datasnaek/youtube-new`)](https://www.kaggle.com/datasets/datasnaek/youtube-new).
2. Put the file at `data/raw/USvideos.csv`.
3. Run:
```bash
python main.py --full
```

## Expected Outputs
- `python main.py` prints the sample comparison table, top features, and error analysis, and saves CSV/JSON files plus 4 PNG charts to `results/sample/`.
- Expected sample numbers: LogReg F1 ~0.3917 (ROC AUC ~0.6390); Random Forest Tuned F1 ~0.3930 (ROC AUC ~0.6682). Randomness is fixed with `RANDOM_SEED = 42` in `config.py`, though small differences (around ±0.01) can happen across different machines or library builds.
- `python main.py --full` saves the full-dataset tables, JSON metrics, and PNG charts to `results/full/`.

## Data & Compute Info
- **Source:** Kaggle *Trending YouTube Video Statistics* (`datasnaek/youtube-new`, CC0 Public Domain), downloaded November 23, 2026.
- **Sample creation:** `data/sample/youtube_sample.csv` (2,531 raw rows / 1,974 unique videos) was created with a fixed-seed random sample (`random_state=42`) from `USvideos.csv` so the code runs offline without downloading the full 60 MB file.
- **Runtime & resources:** Sample run takes ~21 seconds on CPU (< 300 MB RAM). Full run takes ~38 seconds on CPU (< 600 MB RAM). No GPU or paid services are used.
