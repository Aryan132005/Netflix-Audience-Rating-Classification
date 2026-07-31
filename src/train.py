import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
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

# Directories
MODEL_DIR = 'models'
STATIC_IMG_DIR = os.path.join('static', 'images')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_IMG_DIR, exist_ok=True)

def train_and_evaluate():
    print("=" * 60)
    print("STEP 1 & 2: Loading Data & Feature Engineering")
    print("=" * 60)
    
    df = load_and_clean_data()
    fe = NetflixFeatureEngineer()
    X, y, feature_names = fe.fit_transform(df)
    
    label_classes = fe.label_encoder.classes_
    print(f"Total dataset shape: {X.shape}, Target classes ({len(label_classes)}): {label_classes.tolist()}")
    
    # Stratified Train/Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    
    # Class Imbalance Handling: Apply SMOTE on training set only
    print("\nApplying SMOTE for Class Imbalance on Training Data...")
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"Resampled Training set shape: {X_train_res.shape}")

    # STEP 3: Model Training & 5-Fold Stratified Cross-Validation
    print("\n" + "=" * 60)
    print("STEP 3: Multi-Class Model Comparison (5-Fold Stratified CV)")
    print("=" * 60)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    classifiers = {
        'Decision Tree': DecisionTreeClassifier(max_depth=15, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, class_weight='balanced'),
        'Logistic Regression': LogisticRegression(max_iter=500, random_state=42, class_weight='balanced'),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'XGBoost': XGBClassifier(n_estimators=100, eval_metric='mlogloss', random_state=42)
    }
    
    cv_results_summary = []
    trained_baseline_models = {}
    
    scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'f1_weighted']
    
    for name, clf in classifiers.items():
        print(f"Evaluating {name} with 5-Fold CV...")
        scores = cross_validate(clf, X_train_res, y_train_res, cv=skf, scoring=scoring)
        
        # Fit model on full resampled training set
        clf.fit(X_train_res, y_train_res)
        y_pred = clf.predict(X_test)
        
        test_acc = accuracy_score(y_test, y_pred)
        test_f1_macro = f1_score(y_test, y_pred, average='macro')
        test_f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        cv_results_summary.append({
            'Model': name,
            'CV Accuracy': round(float(scores['test_accuracy'].mean()), 4),
            'CV F1 Macro': round(float(scores['test_f1_macro'].mean()), 4),
            'Test Accuracy': round(float(test_acc), 4),
            'Test F1 Macro': round(float(test_f1_macro), 4),
            'Test F1 Weighted': round(float(test_f1_weighted), 4)
        })
        trained_baseline_models[name] = clf
        
    df_cv_results = pd.DataFrame(cv_results_summary)
    print("\nBaseline Model Comparison Table:")
    print(df_cv_results.to_string(index=False))

    # STEP 4: Hyperparameter Tuning (GridSearchCV)
    print("\n" + "=" * 60)
    print("STEP 4: Hyperparameter Tuning via GridSearchCV")
    print("=" * 60)
    
    # 1. Tune Decision Tree
    print("Tuning Decision Tree Classifier...")
    dt_param_grid = {
        'max_depth': [15, 25, None],
        'min_samples_split': [2, 5],
        'criterion': ['gini', 'entropy']
    }
    grid_dt = GridSearchCV(
        DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        dt_param_grid, cv=skf, scoring='f1_macro'
    )
    grid_dt.fit(X_train_res, y_train_res)
    best_dt = grid_dt.best_estimator_
    print(f"Best DT Parameters: {grid_dt.best_params_}")
    print(f"Best DT CV F1-Macro: {grid_dt.best_score_:.4f}")
    
    # 2. Tune Random Forest
    print("\nTuning Random Forest Classifier...")
    rf_param_grid = {
        'n_estimators': [100],
        'max_depth': [20, None],
        'min_samples_split': [2, 5],
        'max_features': ['sqrt']
    }
    grid_rf = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight='balanced'),
        rf_param_grid, cv=skf, scoring='f1_macro'
    )
    grid_rf.fit(X_train_res, y_train_res)
    best_rf = grid_rf.best_estimator_
    print(f"Best RF Parameters: {grid_rf.best_params_}")
    print(f"Best RF CV F1-Macro: {grid_rf.best_score_:.4f}")

    # STEP 5: Final Evaluation & Comparison
    print("\n" + "=" * 60)
    print("STEP 5: Final Evaluation & Performance Comparison")
    print("=" * 60)
    
    rf_pred = best_rf.predict(X_test)
    dt_pred = best_dt.predict(X_test)
    
    best_model = best_rf if f1_score(y_test, rf_pred, average='macro') >= f1_score(y_test, dt_pred, average='macro') else best_dt
    best_model_name = "Tuned Random Forest" if best_model == best_rf else "Tuned Decision Tree"
    best_pred = best_model.predict(X_test)
    
    print(f"\nWinner Model selected: {best_model_name}")
    print("\nClassification Report (Winner Model):")
    cls_report_str = classification_report(y_test, best_pred, target_names=label_classes)
    cls_report_dict = classification_report(y_test, best_pred, target_names=label_classes, output_dict=True)
    print(cls_report_str)

    # Save Models
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'netflix_rating_model.pkl'))
    joblib.dump(fe, os.path.join(MODEL_DIR, 'preprocessor.pkl'))
    
    # Visualizations
    
    # 1. Confusion Matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_classes, yticklabels=label_classes)
    plt.title(f'Multi-Class Confusion Matrix ({best_model_name})', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Predicted Rating Class', fontsize=12, fontweight='bold')
    plt.ylabel('True Rating Class', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # 2. Feature Importance (Top 20 Features)
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:20]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        plt.figure(figsize=(11, 6))
        sns.barplot(x=top_importances, y=top_features, hue=top_features, palette='mako', legend=False)
        plt.title(f'Top 20 Feature Importances ({best_model_name})', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Relative Feature Importance Score', fontsize=12, fontweight='bold')
        plt.ylabel('Feature Name', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_IMG_DIR, 'feature_importance.png'), dpi=300)
        plt.close()

    # 3. Model Comparison Plot
    comparison_data = df_cv_results.copy()
    comparison_data.loc[len(comparison_data)] = {
        'Model': 'Tuned Decision Tree',
        'CV Accuracy': round(float(grid_dt.best_score_), 4),
        'CV F1 Macro': round(float(grid_dt.best_score_), 4),
        'Test Accuracy': round(float(accuracy_score(y_test, dt_pred)), 4),
        'Test F1 Macro': round(float(f1_score(y_test, dt_pred, average='macro')), 4),
        'Test F1 Weighted': round(float(f1_score(y_test, dt_pred, average='weighted')), 4)
    }
    comparison_data.loc[len(comparison_data)] = {
        'Model': 'Tuned Random Forest',
        'CV Accuracy': round(float(grid_rf.best_score_), 4),
        'CV F1 Macro': round(float(grid_rf.best_score_), 4),
        'Test Accuracy': round(float(accuracy_score(y_test, rf_pred)), 4),
        'Test F1 Macro': round(float(f1_score(y_test, rf_pred, average='macro')), 4),
        'Test F1 Weighted': round(float(f1_score(y_test, rf_pred, average='weighted')), 4)
    }

    plt.figure(figsize=(12, 6))
    x = np.arange(len(comparison_data['Model']))
    width = 0.35
    
    plt.bar(x - width/2, comparison_data['Test Accuracy'], width, label='Test Accuracy', color='#3498db')
    plt.bar(x + width/2, comparison_data['Test F1 Macro'], width, label='Test F1 Macro', color='#e74c3c')
    
    plt.xlabel('Classification Model', fontsize=12, fontweight='bold')
    plt.ylabel('Score Metric', fontsize=12, fontweight='bold')
    plt.title('Multi-Class Classifier Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(x, comparison_data['Model'], rotation=25)
    plt.ylim(0, 1.0)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, 'model_comparison.png'), dpi=300)
    plt.close()

    # Save JSON summary
    metrics_summary = {
        'best_model_name': best_model_name,
        'overall_accuracy': round(float(accuracy_score(y_test, best_pred)), 4),
        'macro_f1': round(float(f1_score(y_test, best_pred, average='macro')), 4),
        'weighted_f1': round(float(f1_score(y_test, best_pred, average='weighted')), 4),
        'macro_precision': round(float(precision_score(y_test, best_pred, average='macro', zero_division=0)), 4),
        'macro_recall': round(float(recall_score(y_test, best_pred, average='macro', zero_division=0)), 4),
        'label_classes': label_classes.tolist(),
        'comparison_table': comparison_data.to_dict(orient='records'),
        'classification_report': cls_report_dict
    }
    
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=4)

    print(f"\nTrained models and assets saved to {MODEL_DIR}/ and {STATIC_IMG_DIR}/")
    return comparison_data, metrics_summary

if __name__ == '__main__':
    train_and_evaluate()
