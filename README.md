# 🏠 Real Estate Segmentation Using Unsupervised Machine Learning

**Machine Learning course project** · Helwan National University – Faculty of Computers and Information Technology · 2026/2027, Fall semester
**Track:** Clustering · **Dataset:** Dubizzle Egypt property listings (4,966 raw rows → 4,827 clean listings)

Which kinds of properties exist on the Egyptian market, and what do the properties inside each kind have in common?
There is **no label** in the data, so we let clustering algorithms discover the segments, explain them with real numbers, and
build a Streamlit app that places any new property into a segment.

| Team member | ID | Major | Main responsibility |
|---|---|---|---|
| *Ammar Mahmoud Ali* |931260124 |Data Science |data understanding 
data dictionary&&Streamlit app, Readme, report, slides|
| *Arwa Yasser Ahmed* |931260160 |Data Science |Cleaning + EDA|
| *shahd eltaib Omar* |931240174 |Data Science |Feature engineering + pipeline|
| *Sara adel abd El Aziz* |931260161 |Data Science |Clustering models + tuning|
| *Omar Mohamed Omar* |931240239 |Data Science |Evaluation + interpretation |
---

## 1 · Results at a glance
*(every number below is produced by the notebooks in this repository)*

**Final model: K-Means with K = 6** – silhouette **0.155**, Davies-Bouldin **1.687**, Calinski-Harabasz **941**, stability (ARI on 80 % samples) **0.96**.

| ID | Segment (named from the real numbers) | Share | Median price (EGP M) | Median area (m²) | Median EGP / m² | Avg amenities |
|---|---|---|---|---|---|---|
| 0 | Compact Studios & Starter Apartments | 11.7 % | 3.5 | 82 | 45,211 | 7.1 |
| 1 | Affordable Spacious Apartments (Low EGP/m²) | 17.5 % | 3.7 | 150 | 23,704 | 4.8 |
| 2 | Amenity-Rich Family Apartments | 18.3 % | 6.6 | 160 | 41,667 | 10.9 |
| 3 | Compact High-Value Apartments (Highest EGP/m²) | 16.5 % | 7.2 | 125 | 59,427 | 6.8 |
| 4 | Upper-Mid Family Apartments (5th Settlement Core) | 26.8 % | 8.7 | 178 | 50,601 | 5.4 |
| 5 | Large Premium Family Homes (Duplex & Penthouse) | 9.2 % | 11.0 | 255 | 42,973 | 8.2 |

*Market medians: EGP 6.5 M, 156 m², EGP 44,118 per m², 7.3 amenities.*

**Algorithm comparison** (each algorithm with its own best configuration; `outputs/model_comparison.csv`):

| Algorithm | Best parameters | Clusters | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Noise % | Stability | Usable segmentation? |
|---|---|---|---|---|---|---|---|---|
| **K-Means** | init=random, n_init=20 | **6** | **0.155** | **1.687** | 941 | 0 | 0.96 | **yes** |
| Gaussian Mixture | spherical | 4 | 0.152 | 1.728 | 1,079 | 0 | 0.97 | yes |
| Agglomerative | Ward | 4 | 0.134 | 1.871 | 899 | 0 | 0.27 | yes (unstable) |
| MiniBatch K-Means | batch 1024 | 6 | 0.119 | 1.877 | 859 | 0 | 0.39 | yes (unstable) |
| DBSCAN | eps 1.0, min_samples 20 | 34 | 0.258 * | 1.305 * | 178 * | **43.3** | 0.83 | **no** |

\* DBSCAN's scores are computed only on the 57 % of properties it did not call noise (and it makes 34 clusters), so they are **not comparable** with the others.
At the **same K = 6**, K-Means is first on all four measures (`outputs/model_comparison_same_k.csv`).

> **Honest reading of the scores.** A silhouette of ≈ 0.15 is low: the market is a *continuum* (small → large, cheap → expensive), so neighbouring segments overlap.
> The segments are a *useful partition of a continuous market*, not natural islands. Their value comes from stability (ARI 0.96) and from the clear, data-backed interpretation (notebook 05).

## 2 · Project structure
```
Real_Estate_Segmentation/
├── data/
│   ├── raw/Dubizzle_properties.csv        original file, never modified
│   └── processed/                         properties_clean.csv, properties_features.csv, properties_clustered.csv
├── notebooks/
│   ├── 01_Data_Understanding.ipynb        shape, dictionary, missing values, duplicates, suspicious records
│   ├── 02_Data_Cleaning_EDA.ipynb         cleaning (logged), outliers, SMOTE explanation, 10 EDA charts
│   ├── 03_Feature_Engineering.ipynb       features, scaling demo, VIF, feature-set comparison, pipeline
│   ├── 04_Clustering_Models.ipynb         K-Means, Agglomerative, DBSCAN, GMM, MiniBatch + tuning + comparison
│   └── 05_Model_Evaluation_Interpretation.ipynb   model choice, final model, cluster profiles and names, visuals
├── src/
│   ├── features.py                        feature code shared by the notebooks AND the app (no training/serving skew)
│   └── evaluation.py                      Silhouette/DB/CH helper, silhouette scorer for GridSearchCV, stability (ARI)
├── models/
│   ├── preprocessing_pipeline.pkl         fitted ColumnTransformer (impute + StandardScaler + OneHotEncoder)
│   └── best_clustering_model.pkl          fitted K-Means (K = 6)
├── outputs/
│   ├── figures/                           every chart (PNG) + interactive PCA (HTML)
│   ├── cluster_profiles.csv               profile, name and description of every segment
│   ├── model_comparison.csv               the comparison table (+ model_comparison_same_k.csv)
│   └── cleaning_log.csv, kmeans_k_analysis.csv, feature_set_comparison.csv, best_params.json
├── app.py                                 Streamlit application (bonus B2)
├── run_all.py                             re-runs the five notebooks in order
├── requirements.txt
├── README.md
└── .gitignore
```

## 3 · Dataset
* **Source:** <https://raw.githubusercontent.com/saeed-3laa/Dubizzle_Property_Price_Prediction_Analytics_Dashboard/main/Dubizzle_properties.csv> (Dubizzle Egypt listings).
* **File used:** 4,966 rows × 20 columns, MD5 `9ff61037bd95ef5e2c0a6eab14377945` (the CSV supplied for the project is byte-identical to the file at the source URL).
* **Why it is a good project dataset:** real, and genuinely messy – all columns stored as text, 28 empty-shell rows, 100 re-posted ads, `Not Available` in up to 64 % of some columns, impossible price/area combinations, 554 location strings.
* **Privacy:** the raw file contains seller-identifying columns (`link`, `title`, `seller_name`, `seller_member_since`). They are **never displayed, saved in processed files, or used by the app**; `seller_name` is only used inside notebook 02 to detect re-posted ads.
* ⚠ **Tell your TA.** The *Project Ideas* PDF says that if you replace the suggested dataset you must inform the TA. Send your TA the dataset name and link. Also note that 4,966 rows is a medium-sized dataset; be ready to justify it (real, messy, 20 columns, needs every cleaning step).

## 4 · How to run

### Option A – Google Colab (recommended)
1. Push the project to GitHub (or upload the zip to Colab).
2. In the first cell of **each** notebook run:
   ```python
   !git clone https://github.com/<your-team>/Real_Estate_Segmentation.git
   %cd Real_Estate_Segmentation/notebooks
   ```
   (zip upload: `!unzip -q Real_Estate_Segmentation.zip` then `%cd Real_Estate_Segmentation/notebooks`).
3. Run the notebooks **in order, 01 → 05** (*Runtime → Run all*). Each one reads files written by the previous one.
   Colab already has all the libraries.

Colab links (replace `<your-username>` after you create the repository):
`https://colab.research.google.com/github/<your-username>/Real_Estate_Segmentation/blob/main/notebooks/01_Data_Understanding.ipynb` (change the file name for 02–05).

### Option B – on your computer
```bash
git clone https://github.com/<your-team>/Real_Estate_Segmentation.git
cd Real_Estate_Segmentation
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                              # open notebooks/ and run 01 -> 05
# or run everything without opening Jupyter (about 5-8 minutes):
python run_all.py
```

### Run the Streamlit app
```bash
streamlit run app.py
```
Pick a quick example or type a property; the app applies the **saved pipeline** (`src/features.py` + `models/preprocessing_pipeline.pkl`), assigns the segment with the **saved K-Means model**,
and shows the segment's name and typical price/area/amenities, how close the property is to every segment, its position on a PCA map, and the 5 most similar listings (no seller data).

### Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | open the notebook from the `notebooks/` folder (or the project root); the first cell adds the project root to the path |
| scikit-learn version warning/error when loading a `.pkl` | the pickles were saved with scikit-learn 1.9.1; re-run notebooks **03 and 05** to regenerate them with your version |
| `streamlit: command not found` | `pip install streamlit` |
| Plotly figure is blank on GitHub | GitHub does not run JavaScript; open `outputs/figures/05_pca_interactive.html` in a browser (static PNG versions of all charts are also saved) |

## 5 · Method in short
1. **Understand** the raw file (notebook 01): placeholders, duplicates, formats, suspicious records.
2. **Clean** (notebook 02, every step logged in `outputs/cleaning_log.csv`): `Not Available`/`Error` → missing (never 0); remove 28 empty shells, 100 re-posts and 11 *extreme and inconsistent* outliers (IQR ×3 on the log scale **and** price per m² below the lower fence); luxury listings are kept; parse amenities into 14 binary columns; **no SMOTE / class balancing** because clustering has no labels (explained in the notebook).
3. **Engineer features** (notebook 03): `log_price`, `log_area`, `amenity_count`, `location_group` (areas with < 100 listings → "Other"), furnishing flag. Scaling demonstration (price carries ~100 % of the raw variance), VIF check (price per m² is **not** a feature because it is price ÷ area), six feature sets compared, the most useful features measured.
4. **Encode & scale** with one `ColumnTransformer`: `StandardScaler` for numbers, `OneHotEncoder` for categories (no label encoding), neutral imputation inside the pipeline.
5. **Cluster** (notebook 04): K-Means, Agglomerative, DBSCAN, Gaussian Mixture and MiniBatch K-Means. K is chosen with elbow, silhouette, Davies-Bouldin, Calinski-Harabasz **and stability**. Tuning: `GridSearchCV` with a custom silhouette scorer (K-Means, GMM – both have `predict`), manual `ParameterGrid` for Agglomerative and DBSCAN (no `predict`).
6. **Evaluate without labels**: Silhouette, Davies-Bouldin, Calinski-Harabasz, noise %, cluster sizes, stability. *No accuracy / precision / recall / F1 / ROC-AUC.*
7. **Choose** the model with a transparent rule (notebook 05) and **interpret** every segment: averages and medians, locations, types, amenities, price per m², names backed by automatic fact checks, PCA plots, heatmaps.
8. **Deploy** the saved pipeline + model in the Streamlit app.

## 6 · Course requirements checklist
| Requirement (cover sheet) | Where |
|---|---|
| GitHub team work | section 7 below – **you must create the repository and commit; this zip has no git history** |
| Big, real dataset, messy | section 3; notebook 01 |
| Missing values, duplicates, outliers | notebook 02 (steps 2, 3, 7, 8) |
| Balance uneven classes | **not applicable to clustering**, explained in notebook 02 (step 9) |
| Encoding and scaling | notebook 03 (sections 2 and 5) |
| Run every model studied for the problem type and pick the best with a reason | notebooks 04 (all models) and 05 (selection) |
| GridSearchCV | notebook 04 (K-Means and GMM; manual grids where `GridSearchCV` is invalid) |
| Right metrics for clustering | Silhouette, Davies-Bouldin, Calinski-Harabasz (+ stability) |
| **Bonus B1** – newer versions of a studied model | GMM (probabilistic K-Means), MiniBatch K-Means, k-means++ initialisation |
| **Bonus B2** – simple app / GUI | `app.py` |

> ⚠ **What the course PDFs actually confirm.** The *Project Ideas* PDF names **K-Means** and **Agglomerative Clustering**. It does **not** name DBSCAN, Gaussian Mixture or MiniBatch K-Means.
> Check your lecture notes / ask your TA which clustering models were taught. If DBSCAN or GMM were not taught, present them as the *"newer / extra models"* of bonus B1, not as course material.

## 7 · Team workflow on GitHub
> Every member must contribute **real** commits, branches or pull requests. Nothing in this repository claims that anyone did a task – fill in the table below with what each person *actually* did.

**Proposed split (6 members; with fewer people, merge neighbouring rows)**
| Member | Task | Branch | Deliverables |
|---|---|---|---|
| 1 | Data understanding, data dictionary | `feature/01-data-understanding` | notebook 01, figures `01_*` |
| 2 | Cleaning + EDA | `feature/02-cleaning-eda` | notebook 02, `cleaning_log.csv`, EDA figures |
| 3 | Feature engineering + pipeline | `feature/03-feature-engineering` | notebook 03, `src/features.py`, `preprocessing_pipeline.pkl` |
| 4 | Clustering models + tuning | `feature/04-clustering-models` | notebook 04, `src/evaluation.py`, `model_comparison.csv` |
| 5 | Evaluation + interpretation | `feature/05-interpretation` | notebook 05, `cluster_profiles.csv`, `best_clustering_model.pkl` |
| 6 | Streamlit app, README, report, slides | `feature/app-and-docs` | `app.py`, README, report, presentation |

**Branch and pull-request rules**
1. `main` always works. Nobody pushes directly to `main`.
2. One task = one branch created from `main`: `feature/<number>-<short-name>`, `fix/<what>`, `docs/<what>`.
3. Small, frequent commits with meaningful messages (below). Only **one person edits a given notebook** (notebooks are JSON files and merge badly); if conflicts appear, clear outputs, re-run and commit again.
4. Open a pull request into `main`; **another member reviews it** (every member should review at least one PR). Merge with *Squash and merge* after the checklist is ticked.
5. PR checklist: ☐ notebook runs top to bottom (*Restart & Run all*) ☐ no absolute paths ☐ `random_state=42` ☐ every chart has a title, labels and an interpretation ☐ no seller data ☐ README updated if needed.

**Suggested commit messages** (examples to adapt, not a history)
```
docs: add README and project structure
feat(data): load the raw Dubizzle CSV and build the data dictionary
feat(cleaning): parse price/area to numbers and log every cleaning step
fix(cleaning): keep luxury listings, remove only extreme and inconsistent outliers
feat(eda): add price, area, location, amenity and correlation charts with interpretations
feat(features): add log features, amenity_count and location grouping
feat(pipeline): ColumnTransformer with StandardScaler and OneHotEncoder, save with joblib
feat(models): K-Means elbow/silhouette analysis and GridSearchCV with silhouette scorer
feat(models): add Agglomerative, DBSCAN and GMM with manual parameter grids
feat(eval): comparison table, same-K comparison and stability check
feat(interpretation): cluster profiles, segment names and summary heatmap
feat(app): Streamlit app that assigns a new property to a segment
refactor: move shared feature code to src/features.py
chore: update requirements.txt
```

## 8 · Limitations
* Weak cluster separation (silhouette ≈ 0.155): segments overlap; internal indices also favour compact round clusters, i.e. K-Means.
* Listing (asking) prices of a single snapshot, not sale prices; typing errors may remain; no dates, no coordinates.
* 21 % of the listings do not state their amenities and 17.5 % their furnishing; we imputed neutral values instead of guessing, so the amenity-rich segment contains no "unknown" listing.
* One-hot categories have less influence than numeric features (location influence ≈ 0.08), so location describes the segments more than it creates them.
* Apartment-type units only (≈ 90 % ordinary apartments); no villas, land or rentals; the platform's location names overlap (e.g. "New Cairo" and "5th Settlement").

## 9 · Before you submit
- [ ] Create the GitHub repository, push, and make sure **each** member has commits / branches / PRs.
- [ ] Tell the TA about the dataset (and confirm which clustering models were taught).
- [ ] Fill in the team table at the top of this file and replace `<your-team>` / `<your-username>` placeholders.
- [ ] Re-run notebooks 01 → 05 on Colab once to see that everything works in your environment.
- [ ] Each member can explain: cleaning decisions, why `log` + `StandardScaler`, why no SMOTE, how K-Means works, how K = 6 was chosen, why DBSCAN failed, how clusters were named.

## 10 · Credits
Dataset: Dubizzle Egypt listings, as published at the source URL in section 3 (used for academic purposes). All code, analysis and text in this repository were written for this course project.
