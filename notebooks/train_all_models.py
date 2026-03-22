"""
train_all_models.py — CrashSense v3.0
======================================
26 features (Fitness_of_casuality added back)
10 models (XGBoost + LightGBM removed, AdaBoost added)
SMOTE applied ONLY on training split — test set is original/untouched

Run on Google Colab:
  !pip install imbalanced-learn scikit-learn==1.8.0 joblib pandas numpy
  !python train_all_models.py --csv "RTA Dataset.csv"
"""

import argparse, logging, time, json, warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

RANDOM_STATE  = 42
TEST_SIZE     = 0.20
ARTIFACTS_DIR = Path("app/ml/artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

def banner(msg):
    logger.info("=" * 60)
    logger.info("  %s", msg)
    logger.info("=" * 60)

# ── 26 Features (Fitness_of_casuality added back) ────────────────────────────
# Removed 4 only: Sex_of_driver, Sex_of_casualty,
#                 Work_of_casuality, Casualty_severity (data leakage)
FEATURE_ORDER = [
    "Day_of_week", "Age_band_of_driver", "Educational_level",
    "Vehicle_driver_relation", "Driving_experience", "Type_of_vehicle",
    "Owner_of_vehicle", "Service_year_of_vehicle", "Defect_of_vehicle",
    "Area_accident_occured", "Lanes_or_Medians", "Road_allignment",
    "Types_of_Junction", "Road_surface_type", "Road_surface_conditions",
    "Light_conditions", "Weather_conditions", "Type_of_collision",
    "Number_of_vehicles_involved", "Number_of_casualties",
    "Vehicle_movement", "Casualty_class", "Age_band_of_casualty",
    "Fitness_of_casuality",   # ← Added back in v3
    "Pedestrian_movement", "Cause_of_accident",
]
TARGET = "Accident_severity"


def load_and_clean(csv_path):
    banner("Phase 1 — Load & Clean")
    df = pd.read_csv(csv_path)
    logger.info("Raw shape: %s", df.shape)
    cols = FEATURE_ORDER + [TARGET]
    df = df[[c for c in cols if c in df.columns]]
    df = df.dropna(subset=[TARGET]).drop_duplicates()
    for col in FEATURE_ORDER:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    target_map = {"Slight Injury": 0, "Serious Injury": 1, "Fatal injury": 2, "Fatal Injury": 2}
    df[TARGET] = df[TARGET].map(target_map)
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    logger.info("After clean: %d rows | Class dist: %s", len(df), dict(Counter(df[TARGET])))
    return df


def encode_and_split(df):
    banner("Phase 2 — Encode + Scale + SMOTE (train only)")
    X = df[FEATURE_ORDER].copy()
    y = df[TARGET].values

    encoders = {}
    for col in FEATURE_ORDER:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col.lower()] = le
    X = X.values.astype(float)

    # Split FIRST — test set never sees SMOTE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    logger.info("Train: %d  |  Test: %d (ORIGINAL, no SMOTE)", len(X_train), len(X_test))
    logger.info("Test class dist: %s", dict(Counter(y_test)))

    # Scale — fit on train only, transform both
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # SMOTE — ONLY on training set
    sm = SMOTE(random_state=RANDOM_STATE)
    X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
    logger.info("After SMOTE — Train: %d (was %d)", len(X_train_sm), len(X_train))
    logger.info("SMOTE class dist: %s", dict(Counter(y_train_sm)))

    joblib.dump(scaler,   ARTIFACTS_DIR / "scaler.pkl")
    joblib.dump(encoders, ARTIFACTS_DIR / "encoders.pkl")
    with open(ARTIFACTS_DIR / "feature_order.json", "w") as f:
        json.dump(FEATURE_ORDER, f, indent=2)
    logger.info("Saved: scaler.pkl, encoders.pkl, feature_order.json")

    return X_train_sm, X_test, y_train_sm, y_test


def evaluate_classifier(model, X_test, y_test, train_time):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    row_sums = cm.sum(axis=1)
    per_class_recall = np.where(row_sums > 0, cm.diagonal() / row_sums, 0.0)
    fatal_recall = round(float(per_class_recall[2]) * 100, 2)
    try:
        proba = model.predict_proba(X_test)
        roc = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
    except Exception:
        roc = 0.0
    fi = None
    if hasattr(model, "feature_importances_"):
        raw = model.feature_importances_
        fi = {FEATURE_ORDER[i]: round(float(raw[i]), 6) for i in np.argsort(raw)[::-1][:15]}
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc), 4),
        "fatal_recall": fatal_recall,
        "train_time": round(train_time, 2),
        "confusion_matrix": cm.tolist(),
        "feature_importance": fi,
    }


def evaluate_regressor(model, X_test, y_test, train_time):
    y_pred = np.clip(np.round(model.predict(X_test)).astype(int), 0, 2)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    row_sums = cm.sum(axis=1)
    per_class_recall = np.where(row_sums > 0, cm.diagonal() / row_sums, 0.0)
    fatal_recall = round(float(per_class_recall[2]) * 100, 2)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": 0.0,
        "fatal_recall": fatal_recall,
        "train_time": round(train_time, 2),
        "confusion_matrix": cm.tolist(),
        "feature_importance": None,
    }


def train_and_save(key, model, X_train, X_test, y_train, y_test, label, is_regression=False):
    logger.info("▶  Training: %s", label)
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    m = (evaluate_regressor if is_regression else evaluate_classifier)(model, X_test, y_test, train_time)
    if not is_regression:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        try:
            res = cross_validate(model, X_train, y_train, cv=skf, scoring="f1_weighted", n_jobs=1)
            logger.info("   CV 5-fold weighted F1: %.4f ± %.4f", np.mean(res["test_score"]), np.std(res["test_score"]))
        except Exception:
            pass
    logger.info("   Acc: %.4f  Wt-F1: %.4f  Fatal-R: %.1f%%  Time: %s",
                m["accuracy"], m["weighted_f1"], m["fatal_recall"], f"{train_time:.1f}s")
    joblib.dump(model, ARTIFACTS_DIR / f"model_{key}.pkl")
    logger.info("   Saved: model_%s.pkl", key)
    return m


def train_all_models(X_train, X_test, y_train, y_test):
    banner("Phase 3 — Training 10 Models")
    r = {}

    # 1. Ridge Regression
    r["ridge"] = train_and_save("ridge", Ridge(alpha=1.0),
        X_train, X_test, y_train, y_test, "Ridge Regression", is_regression=True)

    # 2. Lasso Regression
    r["lasso"] = train_and_save("lasso", Lasso(alpha=0.01, max_iter=10000),
        X_train, X_test, y_train, y_test, "Lasso Regression", is_regression=True)

    # 3. Logistic Regression
    r["lr"] = train_and_save("lr",
        LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE),
        X_train, X_test, y_train, y_test, "Logistic Regression")

    # 4. k-Nearest Neighbors
    r["knn"] = train_and_save("knn",
        KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=-1),
        X_train, X_test, y_train, y_test, "k-Nearest Neighbors")

    # 5. Naive Bayes
    r["nb"] = train_and_save("nb", GaussianNB(),
        X_train, X_test, y_train, y_test, "Naive Bayes")

    # 6. Support Vector Machine
    r["svm"] = train_and_save("svm",
        SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE),
        X_train, X_test, y_train, y_test, "Support Vector Machine")

    # 7. Decision Tree
    r["dt"] = train_and_save("dt",
        DecisionTreeClassifier(max_depth=10, criterion="gini", random_state=RANDOM_STATE),
        X_train, X_test, y_train, y_test, "Decision Tree")

    # 8. Random Forest
    r["rf"] = train_and_save("rf",
        RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE),
        X_train, X_test, y_train, y_test, "Random Forest")

    # 9. Gradient Boosting ★ DEFAULT
    r["gb"] = train_and_save("gb",
        GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE),
        X_train, X_test, y_train, y_test, "Gradient Boosting")

    # 10. AdaBoost ← NEW (replaces XGBoost + LightGBM)
    r["ada"] = train_and_save("ada",
        AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3),
            n_estimators=200, learning_rate=0.8,
            random_state=RANDOM_STATE, algorithm="SAMME"
        ),
        X_train, X_test, y_train, y_test, "AdaBoost")

    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="RTA Dataset.csv", help="Path to RTA CSV file")
    args = parser.parse_args()

    banner("CrashSense v3.0 — Training Pipeline")
    logger.info("Features: %d  |  Models: 10  |  SMOTE: train only", len(FEATURE_ORDER))
    logger.info("Features: %s", FEATURE_ORDER)

    df = load_and_clean(args.csv)
    X_train, X_test, y_train, y_test = encode_and_split(df)
    metrics_report = train_all_models(X_train, X_test, y_train, y_test)

    with open(ARTIFACTS_DIR / "metrics_report.json", "w") as f:
        json.dump(metrics_report, f, indent=2)

    banner("RESULTS SUMMARY")
    for key, m in metrics_report.items():
        logger.info("  %-8s  Acc: %.4f  Wt-F1: %.4f  Fatal-R: %.1f%%",
                    key.upper(), m["accuracy"], m["weighted_f1"], m["fatal_recall"])

    banner("Done! Files saved to app/ml/artifacts/")
    logger.info("Copy the entire app/ml/artifacts/ folder to your project")


if __name__ == "__main__":
    main()
