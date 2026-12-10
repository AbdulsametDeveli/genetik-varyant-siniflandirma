"""Karşılaştırılan modeller ve ön işleme adımları."""

import lightgbm as lgb
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TOHUM = 42


def _kategorik_adim():
    return Pipeline([
        ("doldur", SimpleImputer(strategy="constant", fill_value="YOK")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)),
    ])


def doldurmali_on_isleme(sayisal, kategorik):
    """Eksik değerleri dolduran ve ölçekleyen ön işleme (doğrusal model, MLP, RF, GB için).

    Sütunların çoğunda eksik veri olduğu için 'eksik mi?' bilgisi ayrıca
    gösterge sütunu olarak eklenir; eksikliğin kendisi bilgi taşıyabilir.
    """
    return ColumnTransformer([
        ("sayisal", Pipeline([
            ("doldur", SimpleImputer(strategy="median", add_indicator=True)),
            ("olcekle", StandardScaler()),
        ]), sayisal),
        ("kategorik", _kategorik_adim(), kategorik),
    ])


def agac_on_isleme(sayisal, kategorik):
    """Eksik değeri kendisi işleyen modeller için: sayısal sütunlar NaN ile olduğu gibi geçer."""
    return ColumnTransformer([
        ("sayisal", "passthrough", sayisal),
        ("kategorik", _kategorik_adim(), kategorik),
    ])


def modeller(sayisal, kategorik, negatif_pozitif_orani):
    dold = lambda: doldurmali_on_isleme(sayisal, kategorik)  # noqa: E731
    agac = lambda: agac_on_isleme(sayisal, kategorik)  # noqa: E731
    return {
        "Lojistik Regresyon": Pipeline([("on", dold()), ("model", LogisticRegression(
            C=0.05, class_weight="balanced", max_iter=5000))]),
        "Random Forest": Pipeline([("on", dold()), ("model", RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=TOHUM))]),
        "Gradient Boosting": Pipeline([("on", dold()), ("model", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5, random_state=TOHUM))]),
        "HistGradientBoosting": Pipeline([("on", agac()), ("model", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=31, l2_regularization=1.0,
            class_weight="balanced", random_state=TOHUM))]),
        "XGBoost": Pipeline([("on", agac()), ("model", xgb.XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
            colsample_bytree=0.6, scale_pos_weight=negatif_pozitif_orani,
            eval_metric="logloss", n_jobs=-1, random_state=TOHUM, verbosity=0))]),
        "LightGBM": Pipeline([("on", agac()), ("model", lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, class_weight="balanced", random_state=TOHUM, verbose=-1))]),
        "MLP (Sinir Ağı)": Pipeline([("on", dold()), ("model", MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True,
            n_iter_no_change=20, max_iter=500, random_state=TOHUM))]),
    }
