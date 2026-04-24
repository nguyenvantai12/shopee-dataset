import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "processed_shopee_data.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
MODEL_PATH = os.path.join(MODELS_DIR, "shopee_model.pkl")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Load processed data
df = pd.read_csv(PROCESSED_PATH)

# 1. Feature Engineering (Advanced)
print("Engineering features...")
df['rating_score'] = df['ratingAvg'] * df['commentCount']
df['sales_velocity'] = df['sold'] / 30  # Proxy for 30 days

# Define feature groups
num_features = ['priceMin', 'ratingAvg', 'ratingCount', 'commentCount', 'shopFollowerCount', 'rating_score', 'sales_velocity']
text_feature = 'title'

# 2. Train/Test Split
X = df[num_features + [text_feature]]
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Text Processing & Scaling Pipeline
text_transformer = TfidfVectorizer(max_features=1000)
num_transformer = StandardScaler()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_features),
        ('text', text_transformer, text_feature)
    ])

# 4. Model Training & Comparison
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": SVC(probability=True),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

results = []
print("Starting Model Comparison (with 5-Fold Cross Validation)...")

for name, model in models.items():
    clf = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    
    # Cross Validation
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring='accuracy')
    
    # Train on full train set
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    results.append({
        "Model": name,
        "CV Accuracy": np.mean(cv_scores),
        "Test Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-score": f1,
        "ROC-AUC": auc
    })
    print(f"{name} completed.")

# Display results
results_df = pd.DataFrame(results)
print("\nModel Performance Summary:")
print(results_df.to_string(index=False))

# 5. Final Model Selection (Random Forest as requested)
best_model_name = "Random Forest"
final_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', models[best_model_name])
])
final_pipeline.fit(X_train, y_train)

# Save the model
joblib.dump(final_pipeline, MODEL_PATH)
print(f"\nSaved {best_model_name} model to {MODEL_PATH}")

# 6. Evaluation Visualizations
# Confusion Matrix
y_pred_final = final_pipeline.predict(X_test)
cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - {best_model_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
plt.savefig(cm_path)
print(f"Saved {cm_path}")

# Feature Importance (Numerical Features only for simplicity in visualization)
importances = final_pipeline.named_steps['classifier'].feature_importances_
# Note: Feature importance includes TF-IDF features. 
# We'll just show the top numerical ones.
feature_names = num_features + list(final_pipeline.named_steps['preprocessor'].transformers_[1][1].get_feature_names_out())
feat_importances = pd.Series(importances, index=feature_names)
plt.figure(figsize=(10, 6))
feat_importances.nlargest(15).plot(kind='barh')
plt.title('Top 15 Important Features')
plt.tight_layout()
fi_path = os.path.join(REPORTS_DIR, "feature_importance.png")
plt.savefig(fi_path)
print(f"Saved {fi_path}")
