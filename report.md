# Why Aren't You Famous Yet? Predicting Algorithmic Amplification on YouTube

**Author:** Teslim Carew  
**Course:** EAS 510: The Basics of AI (Fall 2026, Project 2)  
**Repository:** [eas510-project2-teselite](https://github.com/teselite/eas510-project2-teselite)

---

## 1. Abstract

A lot of small content creators feel like going viral on social media is mostly luck, or that the algorithm only pushes big accounts. In this project, I wanted to test that idea using real data instead of guessing. I used the Kaggle US YouTube Trending Video Statistics dataset (`USvideos.csv`, 40,949 raw rows) and cleaned it down to 6,351 unique videos to see if basic video metadata and early engagement rates can predict whether a video gets heavily amplified. I defined "Amplified" as the top 20% of videos by peak views (1,888,754 views or more on the training split) and "Standard" as the remaining 80%. To make sure the evaluation was fair and had no data leakage, I dropped raw view, like, dislike, and comment counts from the inputs, computed the top-20% cutoff only on the training set, and ran all scaling and threshold tuning inside 5-fold cross-validation. I compared a balanced Logistic Regression baseline against a Metadata-Only Logistic Regression, Random Forest, Gradient Boosting, and a tuned Random Forest. The tuned Random Forest (threshold = 0.45) performed best on the held-out test set with an F1 score of 0.4420, ROC AUC of 0.7320, and PR AUC of 0.4187, beating the Logistic Regression baseline (F1 = 0.4162, ROC AUC = 0.7044, PR AUC = 0.3750). Feature importance showed that video category (`category_id`, 0.1283) mattered way more than any single engagement rate, with `like_rate` (0.0176) and `dislike_rate` (0.0161) coming in next. The main limitation is that every video in this dataset already made the Trending tab, and we do not have private YouTube stats like watch time, thumbnails, or subscriber counts.

---

## 2. Introduction

If you try to grow a new account on YouTube, TikTok, or Instagram, the hardest part is the cold start. Recommendation algorithms want to keep people on the app as long as possible, so they naturally favor channels and videos that already have strong engagement. For a smaller creator, it can feel random when two videos with similar effort and decent comments get completely different view counts.

The goal of this project is to look at that problem with machine learning instead of just calling it luck. Specifically, I wanted to answer this question:

> **Research Question:** Using only non-leaking video metadata and engagement rates from a video's first trending appearance, how well can standard ML models separate algorithmically amplified YouTube videos (top 20% of peak views) from standard trending videos, and which features matter the most?

I kept the scope realistic for a single-semester project using public Kaggle data (`datasnaek/youtube-new`). Obviously, I cannot rebuild YouTube's actual recommendation engine because I do not have access to user watch histories, click-through rates, or average watch time. Instead, I focused on what a creator can actually see and control: title length, capitalization, tag count, description length, upload time, category, and normalized engagement rates (likes, dislikes, and comments per view). By testing a simple linear model against tree-based models and checking where the best model makes mistakes, I wanted to see how much of viral reach is explained by surface-level signals and how much comes down to things outside the dataset.

---

## 3. Background and Related Work

YouTube's recommendation system is built to narrow millions of videos down to a few suggestions for each user. In their 2016 paper, Covington, Adams, and Sargin explained that YouTube uses a two-stage deep neural network. The first stage (candidate generation) takes a user's watch history and search activity and pulls a few hundred relevant videos. The second stage (ranking) scores those candidates using more detailed video features to predict expected watch time. One key point from their paper is that optimizing only for clicks leads to clickbait, so YouTube weights recommendations by watch time to reward videos people actually finish.

From a machine learning evaluation perspective, predicting breakout videos is an imbalanced classification problem because only a small share of videos hit massive view counts. Provost and Fawcett (2013) point out that plain accuracy is a bad metric for imbalanced classes. If 80% of videos are in the standard class, a model that just guesses "Standard" every time gets 80% accuracy while being completely useless. Because of that, it makes much more sense to focus on Precision, Recall, F1 Score, ROC AUC, and Precision-Recall (PR) curves, and to tune the probability threshold instead of blindly using 0.50.

When I looked at common Kaggle notebooks for `USvideos.csv`, a lot of them get super high scores by doing two things that cause data leakage. First, they use raw `likes` and `comment_count` to predict `views`, which is basically cheating because a video with 5 million views is obviously going to have way more likes than a video with 100,000 views. Second, they split the raw table directly into train and test sets even though the same video appears on multiple days. That lets the model see a video on Day 1 in training and predict the exact same video on Day 2 in testing. In this project, I fixed both issues by deduplicating to one row per unique video, removing all raw volume counts in favor of ratios and metadata, computing the top-20% cutoff only on training data, and keeping all preprocessing inside cross-validation folds.

---

## 4. Data

### 4.1 Source and What One Row Represents
I used `USvideos.csv` from the Kaggle *Trending YouTube Video Statistics* dataset (`datasnaek/youtube-new`, CC0 Public Domain), which I downloaded on November 23, 2026. The raw file has **40,949 rows** and 16 columns. Each row is a daily snapshot of a video on the US YouTube Trending page. Since popular videos often stay on Trending for several days in a row, the same `video_id` shows up multiple times.

### 4.2 Cleaning and Deduplication
All data cleaning is handled in `src/pipeline.py` inside `load_and_clean`:
1. I dropped any rows missing core fields (`video_id`, `views`, `likes`, `dislikes`, `comment_count`, `publish_time`) or with `views <= 0`.
2. Before deduplicating, I grouped by `video_id` and saved each video's maximum `views` across all of its trending days as `peak_views`.
3. I sorted by `trending_date` and dropped duplicate `video_id` entries while keeping `first`. That way, every video appears only once, and its input features come from its earliest trending snapshot while the target is based on its peak views.
4. For text columns (`title`, `tags`, `description`), I filled missing values with empty strings (`""`) so length and tag-count calculations would not crash or drop rows.

On the full dataset, this reduced **40,949 raw rows** down to **6,351 unique videos** (about 6.45 snapshots per video on average). On the bundled sample (`data/sample/youtube_sample.csv`), **2,531 raw rows** cleaned down to **1,974 unique videos**.

### 4.3 Bundled Sample vs. Full Dataset
Because `USvideos.csv` is around 60 MB and should not be committed to GitHub, I created a smaller sample file (`data/sample/youtube_sample.csv`) by taking a fixed-seed random sample (`random_state=42`) from the full CSV. Because the sample was drawn before deduplicating by `video_id`, it has fewer repeated days per video and a slightly higher top-20% view cutoff (**2,176,154 views**) compared to the full dataset (**1,888,754 views**). The sample is there so anyone cloning the repo can run `python main.py` in under a minute without downloading anything. All of my main conclusions in this report are based on the **full dataset** (`results/full/`).

### 4.4 Target and Engineered Features
I labeled a video as **Amplified (1)** if its `peak_views` was at or above the 80th percentile of the training split (1,888,754 views on the full dataset), and **Standard (0)** otherwise. That gives a 20% positive class rate. I built 13 non-leaking features from each video's earliest snapshot:

| Group | Feature | Description |
| :--- | :--- | :--- |
| **Engagement Rates** | `like_rate` | `likes / views` (likes per view) |
| | `dislike_rate` | `dislikes / views` (dislikes per view) |
| | `comment_rate` | `comment_count / views` (comments per view) |
| | `like_to_dislike` | `likes / (dislikes + 1.0)` (smoothed approval ratio) |
| **Text Metadata** | `title_len` | Number of characters in the title |
| | `title_caps_ratio` | Share of uppercase letters in the title |
| | `tag_count` | Number of tags separated by `\|` (0 if `[none]` or blank) |
| | `desc_len` | Number of characters in the description |
| **Timing & Settings** | `publish_hour` | Hour published in UTC (0 to 23) |
| | `publish_dayofweek` | Day of week published (0 = Monday, 6 = Sunday) |
| | `comments_disabled` | 1 if comments are turned off, else 0 |
| | `ratings_disabled` | 1 if likes/dislikes are turned off, else 0 |
| **Category** | `category_id` | YouTube category ID (one-hot encoded) |

### 4.5 Limitations and Biases in the Data
There are two big limitations to keep in mind. First, there is selection bias: every video in `USvideos.csv` already made it onto the Trending tab. Regular uploads from tiny channels with 100 views are not in this dataset at all. So realistically, this project is comparing *huge breakout trending videos* against *average trending videos*, not brand-new channels starting from zero. Second, the dataset is missing the exact metrics YouTube cares about most, like average watch time, retention curves, thumbnail click-through rate, and how many subscribers the channel already had when the video went live.

---

## 5. Methodology

### 5.1 Models Compared
I tested five model setups using the exact same train/test split and random seed (`RANDOM_SEED = 42` in `config.py`):

1. **LogReg (Baseline):** Logistic Regression (`max_iter=1000`, `class_weight="balanced"`) using all 13 features. This is my simple linear baseline from the proposal.
2. **LogReg (Metadata Only):** The exact same Logistic Regression model, but I removed all four engagement-rate features (`like_rate`, `dislike_rate`, `comment_rate`, `like_to_dislike`). I added this to see how much signal exists strictly from pre-upload metadata before anyone even watches the video.
3. **Random Forest (Default Threshold 0.50):** A Random Forest with 200 trees (`max_depth=12`, `min_samples_leaf=5`, `class_weight="balanced"`). I chose this to capture non-linear patterns and interactions between category and engagement rates.
4. **Gradient Boosting (Default Threshold 0.50):** A Gradient Boosting classifier (`n_estimators=150`, `learning_rate=0.05`, `max_depth=4`) with default unweighted classes. I wanted to see if boosting beat bagging, and also see how an unweighted tree model handles the 80/20 class split.
5. **Random Forest (Tuned Threshold):** The pipeline automatically picks whichever base model has the highest 5-fold cross-validation ROC AUC (Random Forest), then searches thresholds from `0.15` to `0.85` (step `0.01`) on the out-of-fold validation probabilities to find the cutoff that maximizes F1 score.

### 5.2 Splitting, Cross-Validation, and Leakage Safeguards
I split the 6,351 unique videos into **5,080 training videos (80%)** and **1,271 test videos (20%)** using stratified splitting so both sets had the same class balance. I used four safeguards to keep the evaluation honest:
* **No duplicate videos across splits:** Deduplicating by `video_id` before splitting guarantees the test set only contains videos the model has never seen.
* **Train-only cutoff:** The 80th-percentile view threshold (1,888,754 views) was calculated only on the 5,080 training videos and then applied to label the test videos.
* **Preprocessing inside pipelines:** `StandardScaler` (for Logistic Regression) and `OneHotEncoder(handle_unknown="ignore")` were placed inside a `ColumnTransformer` and scikit-learn `Pipeline`. That means scaling and encoding were fit only on each training fold during 5-fold `StratifiedKFold` cross-validation.
* **Test set kept untouched:** Model selection and threshold tuning (`t = 0.45`) used only out-of-fold training predictions from `cross_val_predict`. The test set was only used once at the end for final scoring.

### 5.3 Metrics
Since only 20% of videos are in the Amplified class, I focused on metrics that handle class imbalance well (for all of these, **higher is better**):
* **F1 Score:** My main metric for comparing models at a specific threshold because it balances Precision and Recall.
* **Precision and Recall:** Show the tradeoff between false alarms and catching actual breakout videos.
* **ROC AUC:** Measures how well the model ranks Amplified videos above Standard ones across all thresholds.
* **PR AUC (Average Precision):** Focuses specifically on the minority class (a random guesser gets 0.200).

---

## 6. Results

### 6.1 Full Dataset Results (`data/raw/USvideos.csv`)
All full-dataset tables and JSON files are saved in `results/full/`. Higher is better for every metric below.

| Model | CV F1 (5-Fold) | CV ROC AUC | Threshold | Test Precision | Test Recall | Test F1 Score | Test ROC AUC | Test PR AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogReg (Baseline)** | 0.4218 | 0.7002 | 0.50 | 0.3020 | **0.6693** | 0.4162 | 0.7044 | 0.3750 |
| **LogReg (Metadata Only)** | 0.4188 | 0.6994 | 0.50 | 0.3020 | **0.6693** | 0.4162 | 0.6995 | 0.3643 |
| **Random Forest** | 0.4440 | **0.7384** | 0.50 | 0.3965 | 0.4449 | 0.4193 | **0.7320** | **0.4187** |
| **Gradient Boosting** | 0.1667 | 0.7237 | 0.50 | **0.5490** | 0.1102 | 0.1836 | 0.7166 | 0.3938 |
| **Random Forest (Tuned)** | **0.4506** | **0.7384** | **0.45** | 0.3404 | 0.6299 | **0.4420** | **0.7320** | **0.4187** |

*Dataset: Full `USvideos.csv` (5,080 train / 1,271 test unique videos; top-20% cutoff = 1,888,754 views; runtime = 37.82s). Saved in [results/full/model_comparison.csv](results/full/model_comparison.csv).*

![Bar chart comparing Precision, Recall, F1 Score, and ROC AUC across all five models on the full YouTube test set.](results/full/model_comparison.png)

A few clear takeaways come out of this table:
1. **Random Forest beat Logistic Regression:** Random Forest raised CV ROC AUC from 0.7002 to 0.7384 and test ROC AUC from 0.7044 to 0.7320. It also pushed PR AUC up from 0.3750 to 0.4187, which is more than double the 0.20 random baseline.
2. **Tuning the threshold made a real difference:** At the default 0.50 cutoff, Random Forest had better precision than Logistic Regression (0.3965 vs. 0.3020) but much lower recall (0.4449 vs. 0.6693), so their F1 scores were almost tied (0.4193 vs. 0.4162). Dropping the threshold to **0.45** using 5-fold CV boosted recall to 0.6299 while still keeping better precision (0.3404), which brought the test F1 up to **0.4420**.
3. **What did not work well:** Default Gradient Boosting actually ranked videos decently (test ROC AUC = 0.7166), but because it was not class-weighted, its 0.50 threshold was way too strict. It got the highest precision (0.5490) but only caught 11.02% of breakout videos, tanking its F1 score to **0.1836**. Also, removing all four engagement rates from Logistic Regression (Metadata Only) barely changed anything: test F1 stayed at 0.4162 and ROC AUC only dropped by 0.0049. That shows a simple linear model cannot really take advantage of engagement rates on its own.

![Side-by-side ROC curves and Precision-Recall curves for all base models on the full YouTube test set.](results/full/roc_pr_curves.png)

### 6.2 Sample Dataset Check (`data/sample/youtube_sample.csv`)
On the bundled sample (1,974 unique videos; 1,579 train / 395 test; runtime = 21.08s; saved in [results/sample/model_comparison.csv](results/sample/model_comparison.csv)), the overall pattern matched the full run. Random Forest still had the best CV ROC AUC (0.7117 vs. 0.6980 for Logistic Regression), best test ROC AUC (0.6682 vs. 0.6390), and best PR AUC (0.3993 vs. 0.3173). Tuning the threshold on CV (`t = 0.38`) improved Random Forest's test F1 from 0.3556 to 0.3930. The numbers are a bit lower than the full run because the sample has about a third as many unique videos to learn from.

### 6.3 Feature Importance
To see which features actually helped the Random Forest make predictions, I ran permutation importance on the test set (5 repeats, measuring how much ROC AUC drops when each feature is shuffled). Results are saved in [results/full/feature_importance.csv](results/full/feature_importance.csv):

| Rank | Feature | Mean ROC AUC Drop | Std Dev |
| :---: | :--- | :---: | :---: |
| 1 | `category_id` | **0.12825** | 0.01091 |
| 2 | `like_rate` | **0.01759** | 0.00554 |
| 3 | `dislike_rate` | **0.01613** | 0.00380 |
| 4 | `tag_count` | **0.01426** | 0.00217 |
| 5 | `comment_rate` | **0.01343** | 0.00581 |
| 6 | `desc_len` | **0.01247** | 0.00226 |

![Horizontal bar chart showing permutation feature importance on test ROC AUC for the Random Forest model on the full dataset.](results/full/feature_importance.png)

`category_id` is by far the biggest driver (0.12825), more than seven times larger than the second-place feature (`like_rate` at 0.01759). Engagement ratios (`like_rate`, `dislike_rate`, `comment_rate`) and packaging fields (`tag_count`, `desc_len`) all help a little, but none of them come close to the video's category.

### 6.4 Confusion Matrices and Error Analysis
On the 1,271-video test set, the Logistic Regression baseline predicted 563 videos as Amplified (170 TP, 393 FP, 84 FN, 624 TN). Switching to the CV-tuned Random Forest cut false positives by 83 videos (down to **310 FP**) while still catching **160 out of 254** Amplified videos (94 FN, 707 TN).

![Side-by-side confusion matrices comparing the Logistic Regression baseline against the CV-tuned Random Forest on the full test set.](results/full/confusion_matrices.png)

Looking at the average stats for each of the four outcome groups (`results/full/metrics_summary.json`) shows why the model gets certain videos wrong:

| Outcome Group | Count | Median Peak Views | Mean Like Rate | Mean Comment Rate | Mean Dislike Rate | Mean Tag Count | Mean Title Length |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **True Positives (TP)** | 160 | 5,061,681 | 5.63% | 0.56% | 0.14% | 19.90 | 43.91 |
| **False Positives (FP)** | 310 | 564,051 | 4.51% | 0.43% | 0.13% | 22.96 | 47.28 |
| **False Negatives (FN)** | 94 | 3,584,718 | 3.63% | 0.48% | 0.17% | 17.74 | 46.46 |
| **True Negatives (TN)** | 707 | 281,340 | 3.26% | 0.54% | 0.18% | 19.15 | 52.37 |

---

## 7. Discussion

### 7.1 Answering "Why Aren't You Famous Yet?"
The results give a pretty grounded answer to the main question. First, **your content category sets the ceiling**. `category_id` was easily the most important feature in the model. Big mainstream categories like Music and Entertainment simply have a much larger built-in audience than smaller categories like Education or How-To. Even if a creator nails their title and tags, breaking past 1.89 million views is much harder in a smaller niche.

Second, **engagement rates help, but mostly in combination with category**. Dropping engagement rates barely affected the linear Logistic Regression model (test ROC AUC only moved from 0.7044 to 0.6995), whereas Random Forest jumped to 0.7320 by combining category splits with engagement ratios. True Positives had the highest average like rate (**5.63%**) and the shortest average titles (**43.91 characters**), compared to True Negatives (**3.26% like rate**, **52.37 characters**). `dislike_rate` also ranked third in importance, likely because controversial or mainstream viral clips attract more strong reactions than quiet uploads.

### 7.2 What the Errors Tell Us
The **310 False Positives** are probably the most interesting group for small creators. On paper, these videos looked like winners: they had a strong **4.51% like rate**, low dislikes (0.13%), and the highest average tag count (**22.96 tags**). Yet their median peak views topped out at **564,051**, nowhere near the 1.89M cutoff. On the flip side, the **94 False Negatives** hit a median of **3,584,718 views** even though their engagement was pretty average (**3.63% like rate**, 17.74 tags).

That gap shows what public metadata **cannot** explain:
* **Built-in channel size:** A massive channel or celebrity can drop a video with a 3.6% like rate and still cruise past 3.5 million views just from subscriber notifications and homepage pushes (False Negatives). A smaller creator with a 4.5% like rate (False Positives) does not have that automatic push.
* **Watch time and thumbnails:** Just like Covington et al. (2016) described, thumbnails and retention duration are huge for YouTube's ranking system, and none of that is in `USvideos.csv`. That is why even the best model tops out around 0.73 ROC AUC and 0.44 F1.
* **Correlation, not causation:** Feature importance only shows what correlates with high views in this dataset. Making a title 8 characters shorter or adding more tags will not magically force the algorithm to push a video.

### 7.3 Tradeoffs and Next Steps
Lowering the Random Forest threshold from 0.50 to 0.45 highlights a classic tradeoff: to catch 63% of breakout videos, the model has to accept roughly two false positives for every true positive (Precision = 0.3404). Also, this dataset is from an older US YouTube Trending snapshot before YouTube Shorts took over and before public dislike counts were hidden, so modern platforms would have different numbers. If I took this project further, the next step would be pulling channel-level history from the YouTube Data API (like subscriber count and average views over the prior 30 days) and including non-trending videos so the model could actually study the cold-start problem from scratch.

---

## 8. Conclusion

Across 6,351 unique US YouTube trending videos evaluated with a leakage-free pipeline, non-linear tree models outperformed the linear baseline at predicting algorithmic amplification. The CV-tuned Random Forest (`t = 0.45`) improved held-out F1 from 0.4162 to 0.4420, ROC AUC from 0.7044 to 0.7320, and PR AUC from 0.3750 to 0.4187. Content category (`category_id`) was by far the strongest predictor of multi-million-view reach, followed by engagement ratios like `like_rate` and `dislike_rate`. At the same time, the large number of high-engagement false positives and low-engagement false negatives shows that metadata and basic engagement rates only tell part of the story—unobserved factors like channel authority, thumbnails, and watch-time retention still play a major role.

---

## 9. References

1. Covington, P., Adams, J., & Sargin, E. (2016). Deep Neural Networks for YouTube Recommendations. *Proceedings of the 10th ACM Conference on Recommender Systems (RecSys '16)*, 191–198. https://doi.org/10.1145/2959100.2959190
2. Datasnaek. (2018). *Trending YouTube Video Statistics* (`USvideos.csv`, Version 115) [Dataset]. Kaggle. https://www.kaggle.com/datasets/datasnaek/youtube-new (Retrieved November 23, 2026; CC0: Public Domain).
3. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Provost, F., & Fawcett, T. (2013). *Data Science for Business: What You Need to Know about Data Mining and Data-Analytic Thinking*. O'Reilly Media.

---

## 10. Contributions and AI Assistance

This is an individual project completed by **Teslim Carew**.

* **AI Tool Used:** Google Gemini.
* **How it was used:** I used Gemini to help set up the repo folder layout, write and debug the scikit-learn pipeline (`main.py`, `config.py`, `src/pipeline.py`) and matplotlib plotting code, check for data leakage issues, and help organize and edit `README.md` and `report.md`.
* **How I checked the work:** I chose the topic and dataset, downloaded `USvideos.csv` from Kaggle, built the sample file, ran `python3 main.py` and `python3 main.py --full` myself on my MacBook, and checked that every number, table, and image path in `report.md` matched my actual Terminal outputs and saved files in `results/sample/` and `results/full/`.
