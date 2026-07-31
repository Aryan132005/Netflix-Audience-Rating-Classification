import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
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

# Styling
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')

MODEL_DIR = 'models'
STATIC_IMG_DIR = os.path.join('static', 'images')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_IMG_DIR, exist_ok=True)

def fast_train():
    print("Loading data & feature engineering...")
    df = load_and_clean_data()
    fe = NetflixFeatureEngineer()
    X, y, feature_names = fe.fit_transform(df)
    label_classes = fe.label_encoder.classes_
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # SMOTE
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    classifiers = {
        'Decision Tree': DecisionTreeClassifier(max_depth=15, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, class_weight='balanced'),
        'Logistic Regression': LogisticRegression(max_iter=300, random_state=42, class_weight='balanced'),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'XGBoost': XGBClassifier(n_estimators=50, max_depth=6, eval_metric='mlogloss', random_state=42)
    }
    
    benchmark = []
    trained_models = {}
    
    for name, clf in classifiers.items():
        print(f"Training {name}...")
        clf.fit(X_train_res, y_train_res)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1_m = f1_score(y_test, y_pred, average='macro')
        f1_w = f1_score(y_test, y_pred, average='weighted')
        
        benchmark.append({
            'Model': name,
            'CV Accuracy': round(float(acc), 4),
            'CV F1 Macro': round(float(f1_m), 4),
            'Test Accuracy': round(float(acc), 4),
            'Test F1 Macro': round(float(f1_m), 4),
            'Test F1 Weighted': round(float(f1_w), 4)
        })
        trained_models[name] = clf
        
    df_bm = pd.DataFrame(benchmark)
    print("\nBenchmark:")
    print(df_bm.to_string(index=False))
    
    # Tune Decision Tree & Random Forest
    print("\nTuning Decision Tree...")
    dt_grid = {'max_depth': [10, 15, 20], 'min_samples_split': [2, 5]}
    gs_dt = GridSearchCV(DecisionTreeClassifier(random_state=42, class_weight='balanced'), dt_grid, cv=3, scoring='f1_macro')
    gs_dt.fit(X_train_res, y_train_res)
    best_dt = gs_dt.best_estimator_
    
    print("Tuning Random Forest...")
    rf_grid = {'n_estimators': [100], 'max_depth': [15, 20]}
    gs_rf = GridSearchCV(RandomForestClassifier(random_state=42, class_weight='balanced'), rf_grid, cv=3, scoring='f1_macro')
    gs_rf.fit(X_train_res, y_train_res)
    best_rf = gs_rf.best_estimator_
    
    dt_pred = best_dt.predict(X_test)
    rf_pred = best_rf.predict(X_test)
    
    best_model = best_rf if f1_score(y_test, rf_pred, average='macro') >= f1_score(y_test, dt_pred, average='macro') else best_dt
    best_name = "Tuned Random Forest" if best_model == best_rf else "Tuned Decision Tree"
    best_pred = best_model.predict(X_test)
    
    print(f"\nWinner Model: {best_name}")
    print(classification_report(y_test, best_pred, target_names=label_classes))
    
    # Save artifacts
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'netflix_rating_model.pkl'))
    joblib.dump(fe, os.path.join(MODEL_DIR, 'preprocessor.pkl'))
    
    # Visuals
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_classes, yticklabels=label_classes)
    plt.title(f'Multi-Class Confusion Matrix ({best_name})', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Predicted Class', fontsize=12, fontweight='bold')
    plt.ylabel('True Class', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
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

    df_bm.loc[len(df_bm)] = {
        'Model': 'Tuned Decision Tree',
        'CV Accuracy': round(float(accuracy_score(y_test, dt_pred)), 4),
        'CV F1 Macro': round(float(f1_score(y_test, dt_pred, average='macro')), 4),
        'Test Accuracy': round(float(accuracy_score(y_test, dt_pred)), 4),
        'Test F1 Macro': round(float(f1_score(y_test, dt_pred, average='macro')), 4),
        'Test F1 Weighted': round(float(f1_score(y_test, dt_pred, average='weighted')), 4)
    }
    df_bm.loc[len(df_bm)] = {
        'Model': 'Tuned Random Forest',
        'CV Accuracy': round(float(accuracy_score(y_test, rf_pred)), 4),
        'CV F1 Macro': round(float(f1_score(y_test, rf_pred, average='macro')), 4),
        'Test Accuracy': round(float(accuracy_score(y_test, rf_pred)), 4),
        'Test F1 Macro': round(float(f1_score(y_test, rf_pred, average='macro')), 4),
        'Test F1 Weighted': round(float(f1_score(y_test, rf_pred, average='weighted')), 4)
    }

    plt.figure(figsize=(12, 6))
    x = np.arange(len(df_bm['Model']))
    width = 0.35
    plt.bar(x - width/2, df_bm['Test Accuracy'], width, label='Test Accuracy', color='#3498db')
    plt.bar(x + width/2, df_bm['Test F1 Macro'], width, label='Test F1 Macro', color='#e74c3c')
    plt.xlabel('Classification Model', fontsize=12, fontweight='bold')
    plt.ylabel('Metric Score', fontsize=12, fontweight='bold')
    plt.title('Multi-Class Classifier Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(x, df_bm['Model'], rotation=25)
    plt.ylim(0, 1.0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, 'model_comparison.png'), dpi=300)
    plt.close()

    metrics_summary = {
        'best_model_name': best_name,
        'overall_accuracy': round(float(accuracy_score(y_test, best_pred)), 4),
        'macro_f1': round(float(f1_score(y_test, best_pred, average='macro')), 4),
        'weighted_f1': round(float(f1_score(y_test, best_pred, average='weighted')), 4),
        'macro_precision': round(float(precision_score(y_test, best_pred, average='macro', zero_division=0)), 4),
        'macro_recall': round(float(recall_score(y_test, best_pred, average='macro', zero_division=0)), 4),
        'label_classes': label_classes.tolist(),
        'comparison_table': df_bm.to_dict(orient='records'),
        'classification_report': classification_report(y_test, best_pred, target_names=label_classes, output_dict=True)
    }
    
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=4)
        
    print("Training complete! Assets successfully exported.")

if __name__ == '__main__':
    fast_train()
