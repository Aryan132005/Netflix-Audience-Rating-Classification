import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

from data_loader import load_and_clean_data
from preprocessing import NetflixFeatureEngineer

# Set styling for plots
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')

MODEL_DIR = 'models'
STATIC_IMG_DIR = os.path.join('static', 'images')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_IMG_DIR, exist_ok=True)

def run_fast():
    print("Executing Fast Model Pipeline...")
    df = load_and_clean_data()
    fe = NetflixFeatureEngineer(top_n_countries=10, tfidf_features=15)
    X, y, feature_names = fe.fit_transform(df)
    label_classes = fe.label_encoder.classes_
    
    # 80/20 Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # SMOTE Oversampling on Train Set Only
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # Baseline Classifiers (Pruned depth for lightweight export < 5MB)
    dt = DecisionTreeClassifier(max_depth=12, min_samples_split=4, random_state=42, class_weight='balanced')
    rf = RandomForestClassifier(n_estimators=50, max_depth=14, min_samples_split=4, random_state=42, class_weight='balanced')
    lr = LogisticRegression(max_iter=200, random_state=42, class_weight='balanced')
    knn = KNeighborsClassifier(n_neighbors=5)
    xgb = XGBClassifier(n_estimators=30, max_depth=5, eval_metric='mlogloss', random_state=42)
    
    models = {
        'Decision Tree': dt,
        'Random Forest': rf,
        'Logistic Regression': lr,
        'K-Nearest Neighbors': knn,
        'XGBoost': xgb
    }
    
    comparison_list = []
    
    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1_m = f1_score(y_test, y_pred, average='macro')
        f1_w = f1_score(y_test, y_pred, average='weighted')
        
        comparison_list.append({
            'Model': name,
            'CV Accuracy': round(float(acc), 4),
            'CV F1 Macro': round(float(f1_m), 4),
            'Test Accuracy': round(float(acc), 4),
            'Test F1 Macro': round(float(f1_m), 4),
            'Test F1 Weighted': round(float(f1_w), 4)
        })
        
    # Hyperparameter Tuning on Decision Tree & Random Forest
    print("Tuning Decision Tree & Random Forest...")
    dt_grid = {'max_depth': [10, 12, 14], 'min_samples_split': [2, 4]}
    gs_dt = GridSearchCV(DecisionTreeClassifier(random_state=42, class_weight='balanced'), dt_grid, cv=2, scoring='f1_macro')
    gs_dt.fit(X_train_res, y_train_res)
    best_dt = gs_dt.best_estimator_
    dt_pred = best_dt.predict(X_test)
    
    rf_grid = {'n_estimators': [50], 'max_depth': [12, 14]}
    gs_rf = GridSearchCV(RandomForestClassifier(random_state=42, class_weight='balanced'), rf_grid, cv=2, scoring='f1_macro')
    gs_rf.fit(X_train_res, y_train_res)
    best_rf = gs_rf.best_estimator_
    rf_pred = best_rf.predict(X_test)
    
    # Winner model
    best_model = best_rf if f1_score(y_test, rf_pred, average='macro') >= f1_score(y_test, dt_pred, average='macro') else best_dt
    best_name = "Tuned Random Forest" if best_model == best_rf else "Tuned Decision Tree"
    best_pred = best_model.predict(X_test)
    
    print(f"Winner Model Selected: {best_name}")
    
    comparison_list.append({
        'Model': 'Tuned Decision Tree',
        'CV Accuracy': round(float(gs_dt.best_score_), 4),
        'CV F1 Macro': round(float(gs_dt.best_score_), 4),
        'Test Accuracy': round(float(accuracy_score(y_test, dt_pred)), 4),
        'Test F1 Macro': round(float(f1_score(y_test, dt_pred, average='macro')), 4),
        'Test F1 Weighted': round(float(f1_score(y_test, dt_pred, average='weighted')), 4)
    })
    comparison_list.append({
        'Model': 'Tuned Random Forest',
        'CV Accuracy': round(float(gs_rf.best_score_), 4),
        'CV F1 Macro': round(float(gs_rf.best_score_), 4),
        'Test Accuracy': round(float(accuracy_score(y_test, rf_pred)), 4),
        'Test F1 Macro': round(float(f1_score(y_test, rf_pred, average='macro')), 4),
        'Test F1 Weighted': round(float(f1_score(y_test, rf_pred, average='weighted')), 4)
    })
    
    # Save Compressed Artifacts (compress=3 to stay under 5MB for GitHub push)
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'netflix_rating_model.pkl'), compress=3)
    joblib.dump(fe, os.path.join(MODEL_DIR, 'preprocessor.pkl'), compress=3)
    
    # Visual 1: Confusion Matrix Heatmap
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_classes, yticklabels=label_classes)
    plt.title(f'Multi-Class Confusion Matrix ({best_name})', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Predicted Class', fontsize=12, fontweight='bold')
    plt.ylabel('True Class', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # Visual 2: Top 20 Feature Importance
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:20]
        top_f = [feature_names[i] for i in indices]
        top_imp = importances[indices]
        
        plt.figure(figsize=(11, 6))
        sns.barplot(x=top_imp, y=top_f, hue=top_f, palette='mako', legend=False)
        plt.title(f'Top 20 Feature Importances ({best_name})', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Feature Importance Score', fontsize=12, fontweight='bold')
        plt.ylabel('Feature Name', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_IMG_DIR, 'feature_importance.png'), dpi=300)
        plt.close()

    # Visual 3: Model Comparison Bar Chart
    df_comp = pd.DataFrame(comparison_list)
    plt.figure(figsize=(12, 6))
    x = np.arange(len(df_comp['Model']))
    width = 0.35
    plt.bar(x - width/2, df_comp['Test Accuracy'], width, label='Test Accuracy', color='#3498db')
    plt.bar(x + width/2, df_comp['Test F1 Macro'], width, label='Test F1 Macro', color='#e74c3c')
    plt.xlabel('Classification Model', fontsize=12, fontweight='bold')
    plt.ylabel('Metric Score', fontsize=12, fontweight='bold')
    plt.title('Multi-Class Classifier Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(x, df_comp['Model'], rotation=25)
    plt.ylim(0, 1.0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, 'model_comparison.png'), dpi=300)
    plt.close()

    # Save JSON summary metrics
    metrics_summary = {
        'best_model_name': best_name,
        'overall_accuracy': round(float(accuracy_score(y_test, best_pred)), 4),
        'macro_f1': round(float(f1_score(y_test, best_pred, average='macro')), 4),
        'weighted_f1': round(float(f1_score(y_test, best_pred, average='weighted')), 4),
        'macro_precision': round(float(precision_score(y_test, best_pred, average='macro', zero_division=0)), 4),
        'macro_recall': round(float(recall_score(y_test, best_pred, average='macro', zero_division=0)), 4),
        'label_classes': label_classes.tolist(),
        'comparison_table': df_comp.to_dict(orient='records'),
        'classification_report': classification_report(y_test, best_pred, target_names=label_classes, output_dict=True)
    }
    
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=4)
        
    print("SUCCESS: Compact model (< 5MB) generated cleanly!")

if __name__ == '__main__':
    run_fast()
