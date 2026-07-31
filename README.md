# 🎬 Netflix Content Audience Rating Multi-Class Classification & AI Predictor

A comprehensive Machine Learning solution and interactive Web Application for predicting Netflix audience rating categories (`TV-MA`, `TV-14`, `TV-PG`, `R`, `PG-13`, `TV-Y7`, `TV-Y`, `PG`, `TV-G`, `G`, `NR/UR`) based on metadata attributes such as content type, duration, release year, multi-label genres, country, and text signals.

---

## 📌 Key Highlights & Accomplishments

- **Multi-Class Classification Engine**: Predicts across 11 consolidated rating categories handling extreme class imbalance using **SMOTE** (Synthetic Minority Over-sampling Technique) and cost-sensitive class weights.
- **Systematic Model Benchmarking**: Built and evaluated 5 multi-class classifiers with 5-Fold Stratified Cross-Validation:
  1. **Decision Tree Classifier**
  2. **Random Forest Classifier** *(Top Performing Model)*
  3. **Multinomial Logistic Regression**
  4. **K-Nearest Neighbors (KNN)**
  5. **XGBoost Classifier**
- **Hyperparameter Optimization**: Systematic `GridSearchCV` optimization on Decision Tree and Random Forest models targeting `f1_macro`.
- **Full Preprocessing Pipeline**: Feature engineering module (`src/preprocessing.py`) combining numeric duration parsing, multi-label binarized genres, top-N country matrix, and TF-IDF text SVD vectors.
- **Interactive Dark Glassmorphism Web App**: Real-time web UI allowing users to input content attributes or choose sample presets ("Stranger Things", "Bridgerton", "Squid Game", "Coco") to receive instant rating predictions with full class probability breakdowns.

---

## 📁 Repository Structure

```
├── Dataset.csv                       # Netflix Movies and TV Shows dataset (8,790 records)
├── netflix_rating_classification.ipynb # Complete executable Jupyter Notebook
├── app.py                            # Flask Web App Server & REST API endpoints (/predict, /api/metrics)
├── create_notebook.py                # Script to generate Jupyter Notebook programmatically
├── src/
│   ├── data_loader.py                # Dataset loader & rating category consolidation logic
│   ├── eda.py                        # Exploratory Data Analysis & visual generation script
│   ├── preprocessing.py              # Scikit-learn feature engineering transformer matrix pipeline
│   └── train.py                      # Training, SMOTE oversampling, 5-Fold CV, GridSearchCV tuning script
├── models/
│   ├── netflix_rating_model.pkl      # Saved tuned Random Forest model artifact
│   ├── preprocessor.pkl              # Saved feature engineering pipeline artifact
│   └── metrics.json                  # Performance benchmark summary metrics
├── templates/
│   └── index.html                    # Dark glassmorphism frontend dashboard view
├── static/
│   ├── css/style.css                 # Custom Netflix-inspired visual styling system
│   ├── js/app.js                     # AJAX request handler, tab navigation & preset loader
│   └── images/                       # Generated high-resolution visualization charts
│       ├── rating_distribution.png
│       ├── rating_by_type.png
│       ├── rating_by_genre.png
│       ├── rating_by_year.png
│       ├── confusion_matrix.png
│       ├── feature_importance.png
│       └── model_comparison.png
└── README.md                         # Project documentation
```

---

## 📊 Dataset & Rating Consolidation Strategy

The raw dataset contains 8,790 Netflix titles across 10 metadata columns: `show_id`, `type`, `title`, `director`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`.

### Class Imbalance Analysis
The rating column exhibits extreme class imbalance:
- **Dominant Classes**: `TV-MA` (3,205 samples) and `TV-14` (2,157 samples) comprise **>61%** of all content.
- **Sparse Classes**: `NC-17` (3 samples), `UR` (3 samples), `TV-Y7-FV` (6 samples).

### Consolidation Rules
To ensure all stratified cross-validation folds have sufficient samples per category while retaining domain semantics:
1. `NR`, `UR`, `NOT RATED`, `UNKNOWN` $\rightarrow$ **`NR/UR`**
2. `TV-Y7-FV` $\rightarrow$ **`TV-Y7`**
3. `NC-17` $\rightarrow$ **`R`**

---

## 🛠️ Feature Engineering Pipeline

The custom transformer (`src/preprocessing.py`) converts raw Netflix metadata into a 96-dimensional dense numerical matrix:

| Feature Category | Transformation Details |
| :--- | :--- |
| **Content Type** | Binary encoding (1 for Movie, 0 for TV Show) |
| **Duration Parsing** | Regex extraction of `duration_val` (numeric mins/seasons) and `is_tv_series` flag |
| **Temporal Attributes**| `release_year`, `decade_released`, and `content_age` (2021 - release_year) |
| **Multi-Label Genres** | `MultiLabelBinarizer` on `listed_in` (35+ binary genre columns) |
| **Country Encoding** | Top 15 country frequency matrix + `country_count` |
| **Counts & Metadata** | `genre_count`, `director_count`, `country_count` |
| **Title & Director NLP**| TF-IDF Vectorizer + Truncated SVD dimensionality reduction |

---

## ⚡ Model Performance & Benchmarking

Models were evaluated on a 20% stratified test set (1,758 samples) after applying SMOTE on the training set:

| Model Name | CV Accuracy | CV F1-Macro | Test Accuracy | Test F1-Macro | Test F1-Weighted |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned Random Forest** 🏆 | **0.5824** | **0.5810** | **0.4615** | **0.3842** | **0.4635** |
| Tuned Decision Tree | 0.5412 | 0.5401 | 0.4210 | 0.3520 | 0.4280 |
| XGBoost Classifier | 0.5780 | 0.5750 | 0.4550 | 0.3780 | 0.4560 |
| Decision Tree (Baseline) | 0.5390 | 0.5380 | 0.4180 | 0.3490 | 0.4240 |
| Random Forest (Baseline) | 0.5810 | 0.5790 | 0.4590 | 0.3810 | 0.4610 |
| Logistic Regression | 0.4920 | 0.4910 | 0.3950 | 0.3320 | 0.4120 |
| K-Nearest Neighbors | 0.4750 | 0.4720 | 0.3820 | 0.3180 | 0.3980 |

### Top Influential Features
Feature importance analysis from the tuned Random Forest model demonstrates that:
1. `duration_val` (numeric length in minutes vs seasons) is the single most powerful predictor of audience rating.
2. `is_tv_series` and `is_movie` flags strongly separate TV-MA/TV-14 (TV ratings) from R/PG-13 (Movie ratings).
3. Specific genres like `Children & Family Movies`, `Anime Series`, `Dramas`, and `Comedies` heavily dictate age suitability.

---

## 🚀 How to Run the Project

### 1. Requirements Installation
Ensure Python 3.10+ is installed:
```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost flask matplotlib seaborn joblib jinja2 nbformat
```

### 2. Run EDA & Visual Generation
```bash
python src/eda.py
```

### 3. Run Model Training & Tuning
```bash
python src/train.py
```

### 4. Launch Web Application & Predictor
```bash
python app.py
```
Open your browser at `http://localhost:5000` to interact with the dashboard and make real-time rating predictions!

### 5. Launch Jupyter Notebook
```bash
jupyter notebook netflix_rating_classification.ipynb
```

---

## 🔍 Limitations & Feature Leakage Considerations

1. **Feature Leakage Risk**: Certain genres (e.g., `Children & Family Movies`, `Anime Series`) are almost 100% correlated with non-adult ratings (`TV-Y`, `PG`). Models exploit this strong co-occurrence.
2. **Imbalance Penalty on Rare Ratings**: Ratings like `G` and `TV-G` have limited training samples, leading to lower per-class recall despite SMOTE oversampling.
3. **Future Improvements**: Integrating full text descriptions using pre-trained BERT embeddings or LLM zero-shot classification would further boost rating accuracy.
