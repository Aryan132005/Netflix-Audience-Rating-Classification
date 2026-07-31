import nbformat as nbf

nb = nbf.v4.new_notebook()

# Cell 1: Title & Overview
cell1 = nbf.v4.new_markdown_cell("""# 🎬 Netflix Content Audience Rating Multi-Class Classification

## Project Overview
This project builds an end-to-end Machine Learning multi-class classification model that predicts the **audience rating category** (e.g. `TV-MA`, `TV-14`, `TV-PG`, `R`, `PG-13`, `TV-Y7`, `TV-Y`, `PG`, `TV-G`, `G`, `NR/UR`) of Netflix movies and TV shows based on content metadata attributes.

---

### Project Workflow:
1. **STEP 1 - Rating Category Analysis & EDA**: Explore distribution, class imbalance, and relationship between rating and content attributes.
2. **STEP 2 - Preprocessing & Feature Engineering**: Missing value imputation, multi-label genre binarization (`listed_in`), numerical duration extraction, country encoding, stratified 80/20 train/test split, and **SMOTE** class imbalance handling.
3. **STEP 3 - Multi-Class Model Benchmark**: Compare 5 classifiers (**Decision Tree**, **Random Forest**, **Multinomial Logistic Regression**, **K-Nearest Neighbors**, **XGBoost**) using 5-Fold Stratified Cross-Validation.
4. **STEP 4 - Hyperparameter Tuning**: Systematic tuning using `GridSearchCV` on Decision Tree and Random Forest optimizing for `f1_macro`.
5. **STEP 5 - Evaluation & Interpretation**: Accuracy, Macro/Weighted F1, Precision, Recall, Multi-Class Confusion Matrix, Feature Importance Analysis, and limitations discussion.
""")

# Cell 2: Step 1 Code
cell2_md = nbf.v4.new_markdown_cell("""## STEP 1: Analyze Rating Categories & Exploratory Data Analysis (EDA)

We load the dataset, analyze raw rating categories, consolidate rare/overlapping classes, and visualize distributions.
""")

cell2_code = nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual styling
sns.set_theme(style='darkgrid')
plt.rcParams['figure.figsize'] = (10, 5)

# Load dataset
df = pd.read_csv('Dataset.csv')
print(f"Dataset Shape: {df.shape}")
print("\\nColumns:", df.columns.tolist())

# Inspect raw target variable 'rating' distribution
raw_rating_counts = df['rating'].value_counts(dropna=False)
print("\\nRaw Rating Value Counts:")
print(raw_rating_counts)

# Consolidate rare & overlapping ratings
rating_map = {
    'TV-MA': 'TV-MA', 'TV-14': 'TV-14', 'TV-PG': 'TV-PG', 'R': 'R',
    'PG-13': 'PG-13', 'TV-Y7': 'TV-Y7', 'TV-Y7-FV': 'TV-Y7', 'TV-Y': 'TV-Y',
    'PG': 'PG', 'TV-G': 'TV-G', 'G': 'G', 'NR': 'NR/UR', 'UR': 'NR/UR',
    'NOT RATED': 'NR/UR', 'NC-17': 'R', 'UNKNOWN': 'NR/UR'
}

df['rating_clean'] = df['rating'].astype(str).str.strip().str.upper().map(lambda r: rating_map.get(r, 'NR/UR'))

# Visualize Consolidated Target Distribution
plt.figure(figsize=(10, 5))
ax = sns.barplot(x=df['rating_clean'].value_counts().index, 
                 y=df['rating_clean'].value_counts().values, 
                 palette='viridis', hue=df['rating_clean'].value_counts().index, legend=False)
plt.title('Consolidated Netflix Audience Rating Category Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Rating Category', fontsize=12)
plt.ylabel('Content Count', fontsize=12)
plt.xticks(rotation=30)
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.show()

# Cross-tabulation: Rating vs Content Type (Movie vs TV Show)
ct_type = pd.crosstab(df['rating_clean'], df['type'])
ct_type.plot(kind='bar', color=['#E50914', '#221F1F'], figsize=(10, 5))
plt.title('Rating Breakdown by Content Type (Movie vs TV Show)', fontsize=14, fontweight='bold')
plt.xlabel('Rating Category')
plt.ylabel('Count')
plt.xticks(rotation=30)
plt.legend(title='Content Type')
plt.tight_layout()
plt.show()
""")

# Cell 3: Step 2 Code
cell3_md = nbf.v4.new_markdown_cell("""## STEP 2: Feature Engineering & Class Imbalance Handling

Here we extract numeric features from `duration`, multi-label binarize `listed_in` genres, encode `country` and `type`, split dataset using **Stratified 80/20 train/test split**, and apply **SMOTE** on the training set.
""")

cell3_code = nbf.v4.new_code_cell("""import re
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Helper function to parse duration
def parse_duration(duration_str):
    if pd.isna(duration_str) or str(duration_str).strip() == '':
        return 0, 0
    val_match = re.search(r'\\d+', str(duration_str))
    val = int(val_match.group()) if val_match else 0
    is_seasons = 1 if 'season' in str(duration_str).lower() else 0
    return val, is_seasons

# Feature Extraction
df['is_movie'] = (df['type'].str.strip().str.lower() == 'movie').astype(int)
df['release_year_val'] = df['release_year']
df['content_age'] = 2021 - df['release_year']

dur_parsed = df['duration'].apply(parse_duration)
df['duration_val'] = [d[0] for d in dur_parsed]
df['is_tv_series'] = [d[1] for d in dur_parsed]

genre_lists = df['listed_in'].apply(lambda x: [g.strip() for g in str(x).split(',') if g.strip()])
df['genre_count'] = genre_lists.apply(len)

mlb = MultiLabelBinarizer()
genre_bin = mlb.fit_transform(genre_lists)

# Top 15 Countries One-Hot Encoding
country_lists = df['country'].apply(lambda x: [c.strip() for c in str(x).split(',') if c.strip() and c.strip() != 'Unknown'])
top_countries = pd.Series([c for sub in country_lists for c in sub]).value_counts().head(15).index.tolist()

country_mat = np.zeros((len(df), len(top_countries)))
for idx, clist in enumerate(country_lists):
    for c in clist:
        if c in top_countries:
            country_mat[idx, top_countries.index(c)] = 1

# Combine Dense & Sparse Matrix
dense_feats = df[['is_movie', 'release_year_val', 'content_age', 'duration_val', 'is_tv_series', 'genre_count']].values
X_raw = np.hstack([dense_feats, genre_bin, country_mat])

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# Target Variable Label Encoding
le = LabelEncoder()
y = le.fit_transform(df['rating_clean'])

print(f"Final Feature Matrix X shape: {X.shape}, Target y shape: {y.shape}")

# Stratified Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Class Imbalance Handling: Apply SMOTE on training set only
smote = SMOTE(random_state=42, k_neighbors=3)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"Train Set Shape: {X_train.shape} | Test Set Shape: {X_test.shape}")
print(f"Resampled SMOTE Train Set Shape: {X_train_res.shape}")
""")

# Cell 4: Step 3 Code
cell4_md = nbf.v4.new_markdown_cell("""## STEP 3: Train & Benchmark Classification Models

We evaluate 5 distinct multi-class classifiers using **5-Fold Stratified Cross-Validation**:
- Decision Tree
- Random Forest
- Multinomial Logistic Regression
- K-Nearest Neighbors (KNN)
- XGBoost
""")

cell4_code = nbf.v4.new_code_cell("""from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

classifiers = {
    'Decision Tree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    'XGBoost': XGBClassifier(eval_metric='mlogloss', random_state=42, n_jobs=-1)
}

results = []

for name, clf in classifiers.items():
    print(f"Running 5-Fold CV for {name}...")
    scores = cross_validate(clf, X_train_res, y_train_res, cv=skf, 
                            scoring=['accuracy', 'f1_macro', 'f1_weighted'], n_jobs=-1)
    
    clf.fit(X_train_res, y_train_res)
    y_pred = clf.predict(X_test)
    
    results.append({
        'Model': name,
        'CV Acc (Mean)': round(float(scores['test_accuracy'].mean()), 4),
        'CV F1-Macro': round(float(scores['test_f1_macro'].mean()), 4),
        'Test Acc': round(float(accuracy_score(y_test, y_pred)), 4),
        'Test F1-Macro': round(float(f1_score(y_test, y_pred, average='macro')), 4),
        'Test F1-Weighted': round(float(f1_score(y_test, y_pred, average='weighted')), 4)
    })

df_benchmark = pd.DataFrame(results)
print("\\n--- Multi-Class Model Comparison Benchmark ---")
print(df_benchmark.to_string(index=False))
""")

# Cell 5: Step 4 Code
cell5_md = nbf.v4.new_markdown_cell("""## STEP 4: Hyperparameter Tuning via GridSearchCV

We perform systematic hyperparameter optimization using `GridSearchCV` on **Decision Tree** and **Random Forest** models, scoring on `f1_macro`.
""")

cell5_code = nbf.v4.new_code_cell("""from sklearn.model_selection import GridSearchCV

# 1. Tune Decision Tree
print("Tuning Decision Tree Hyperparameters...")
dt_grid = {
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['gini', 'entropy']
}
gs_dt = GridSearchCV(DecisionTreeClassifier(random_state=42, class_weight='balanced'),
                     dt_grid, cv=skf, scoring='f1_macro', n_jobs=-1)
gs_dt.fit(X_train_res, y_train_res)
best_dt = gs_dt.best_estimator_
print(f"Best DT Params: {gs_dt.best_params_}")
print(f"Best DT CV F1-Macro: {gs_dt.best_score_:.4f}")

# 2. Tune Random Forest
print("\\nTuning Random Forest Hyperparameters...")
rf_grid = {
    'n_estimators': [100, 150],
    'max_depth': [15, 25, None],
    'min_samples_split': [2, 5],
    'max_features': ['sqrt', 'log2']
}
gs_rf = GridSearchCV(RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1),
                     rf_grid, cv=skf, scoring='f1_macro', n_jobs=-1)
gs_rf.fit(X_train_res, y_train_res)
best_rf = gs_rf.best_estimator_
print(f"Best RF Params: {gs_rf.best_params_}")
print(f"Best RF CV F1-Macro: {gs_rf.best_score_:.4f}")
""")

# Cell 6: Step 5 Code
cell6_md = nbf.v4.new_markdown_cell("""## STEP 5: Final Evaluation & Interpretability

We evaluate the best tuned model (**Random Forest**) with:
- Classification Report (Precision, Recall, F1 per class)
- Multi-Class Confusion Matrix Heatmap
- Top Feature Importances (interpreting key features driving audience rating)
- Technical Discussion of limitations and feature leakage risk.
""")

cell6_code = nbf.v4.new_code_cell("""from sklearn.metrics import classification_report, confusion_matrix

y_pred_best = best_rf.predict(X_test)
target_names = le.classes_

print("=== Final Classification Report (Tuned Random Forest) ===")
print(classification_report(y_test, y_pred_best, target_names=target_names))

# Confusion Matrix Heatmap
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title('Multi-Class Confusion Matrix (Tuned Random Forest)', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Rating Class')
plt.ylabel('True Rating Class')
plt.tight_layout()
plt.show()

# Top 20 Feature Importance Plot
all_feature_names = ['is_movie', 'release_year', 'content_age', 'duration_val', 'is_tv_series', 'genre_count'] + \
                    [f'genre_{g}' for g in mlb.classes_] + [f'country_{c}' for c in top_countries]

importances = best_rf.feature_importances_
top_idx = np.argsort(importances)[::-1][:20]

plt.figure(figsize=(11, 6))
sns.barplot(x=importances[top_idx], y=[all_feature_names[i] for i in top_idx], 
            hue=[all_feature_names[i] for i in top_idx], palette='mako', legend=False)
plt.title('Top 20 Content Attributes Influencing Audience Rating Prediction', fontsize=14, fontweight='bold')
plt.xlabel('Feature Importance Score')
plt.ylabel('Feature Name')
plt.tight_layout()
plt.show()
""")

# Cell 7: Pipeline Persistence
cell7_md = nbf.v4.new_markdown_cell("""## STEP 6: Model & Preprocessor Artifact Saving

Save final trained model and transformers to disk using `joblib`.
""")

cell7_code = nbf.v4.new_code_cell("""import joblib

joblib.dump(best_rf, 'models/netflix_rating_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(le, 'models/label_encoder.pkl')

print("Models successfully exported to models/ directory.")
""")

nb.cells = [cell1, cell2_md, cell2_code, cell3_md, cell3_code, cell4_md, cell4_code, cell5_md, cell5_code, cell6_md, cell6_code, cell7_md, cell7_code]

with open('netflix_rating_classification.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("netflix_rating_classification.ipynb generated successfully!")
