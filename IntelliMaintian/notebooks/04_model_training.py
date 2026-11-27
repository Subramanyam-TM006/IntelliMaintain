# notebooks/04_model_training.py
from pathlib import Path
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # save plots to files, no windows to close
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, roc_curve, classification_report)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / 'models'
MODEL_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------
# 1. Load raw data and prepare it
# ---------------------------------------------------------------
RENAME = {
    'Air temperature [K]': 'air_temp',
    'Process temperature [K]': 'process_temp',
    'Rotational speed [rpm]': 'rpm',
    'Torque [Nm]': 'torque',
    'Tool wear [min]': 'tool_wear',
}
NUM_COLS = ['air_temp', 'process_temp', 'rpm', 'torque', 'tool_wear',
            'temp_diff', 'power']
CAT_COLS = ['Type']

df = pd.read_csv(BASE_DIR / 'dataset' / 'ai4i2020.csv').rename(columns=RENAME)
df['temp_diff'] = df['process_temp'] - df['air_temp']
df['power'] = df['torque'] * df['rpm'] * 2 * 3.14159 / 60

X = df[CAT_COLS + NUM_COLS]
y = df['Machine failure']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print("Train:", X_train.shape, "| Test:", X_test.shape)

# ---------------------------------------------------------------
# 2. Models (preprocessing is inside each pipeline)
# ---------------------------------------------------------------
ratio = (y_train == 0).sum() / (y_train == 1).sum()

def make_prep():
    return ColumnTransformer([
        ('num', StandardScaler(), NUM_COLS),
        ('cat', OneHotEncoder(drop='first'), CAT_COLS),
    ])

models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                            random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'XGBoost': XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                             scale_pos_weight=ratio, eval_metric='logloss',
                             random_state=42),
}

# ---------------------------------------------------------------
# 3. Train
# ---------------------------------------------------------------
pipelines = {}
for name, clf in models.items():
    pipe = Pipeline([('prep', make_prep()), ('clf', clf)])
    pipe.fit(X_train, y_train)
    pipelines[name] = pipe
    print("Trained:", name)

# ---------------------------------------------------------------
# 4. Evaluate and compare
# ---------------------------------------------------------------
rows = []
for name, pipe in pipelines.items():
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    rows.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, pred),
        'Precision': precision_score(y_test, pred, zero_division=0),
        'Recall': recall_score(y_test, pred),
        'F1': f1_score(y_test, pred),
        'ROC-AUC': roc_auc_score(y_test, proba),
        'PR-AUC': average_precision_score(y_test, proba),
    })

results = pd.DataFrame(rows).sort_values('F1', ascending=False).round(3)
print("\nModel comparison:\n", results.to_string(index=False))

best_name = results.iloc[0]['Model']
print("\nBest model by F1:", best_name)
print(classification_report(y_test, pipelines[best_name].predict(X_test),
                            target_names=['No failure', 'Failure']))

# ---------------------------------------------------------------
# 5. Save models and results
# ---------------------------------------------------------------
joblib.dump(pipelines[best_name], MODEL_DIR / 'best_model.joblib')
for name, pipe in pipelines.items():
    joblib.dump(pipe, MODEL_DIR / f"{name.replace(' ', '_').lower()}.joblib")
results.to_csv(MODEL_DIR / 'model_comparison.csv', index=False)
print("\nSaved models to:", MODEL_DIR)

# ---------------------------------------------------------------
# 6. Plots saved as images (no windows)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (name, pipe) in zip(axes, pipelines.items()):
    sns.heatmap(confusion_matrix(y_test, pipe.predict(X_test)),
                annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(name); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig(MODEL_DIR / 'confusion_matrices.png', dpi=120)
plt.close()

for name, pipe in pipelines.items():
    fpr, tpr, _ = roc_curve(y_test, pipe.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=name)
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False positive rate'); plt.ylabel('True positive rate')
plt.title('ROC curves'); plt.legend()
plt.savefig(MODEL_DIR / 'roc_curves.png', dpi=120)
plt.close()
print("Saved plots to models/ (confusion_matrices.png, roc_curves.png)")