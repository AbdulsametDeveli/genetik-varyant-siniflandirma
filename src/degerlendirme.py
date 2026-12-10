"""Çapraz doğrulama, metrikler ve karar eşiği seçimi."""

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ESIKLER = np.round(np.arange(0.05, 0.951, 0.01), 2)


def katlar(n_katman=5, tohum=42):
    return StratifiedKFold(n_splits=n_katman, shuffle=True, random_state=tohum)


def oof_olasilik(model, X, y, cv):
    """Her örnek için, o örneği görmemiş modelin verdiği olasılık (out-of-fold)."""
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]


def metrikler(y, olasilik, esik=0.5):
    tahmin = (olasilik >= esik).astype(int)
    return {
        "esik": float(esik),
        "F1": f1_score(y, tahmin),
        "MCC": matthews_corrcoef(y, tahmin),
        "PR-AUC": average_precision_score(y, olasilik),
        "ROC-AUC": roc_auc_score(y, olasilik),
        "Dengeli Doğruluk": balanced_accuracy_score(y, tahmin),
        "Kesinlik": precision_score(y, tahmin, zero_division=0),
        "Duyarlılık": recall_score(y, tahmin, zero_division=0),
        "Özgüllük": recall_score(1 - np.asarray(y), 1 - tahmin, zero_division=0),
    }


def esik_egrisi(y, olasilik):
    return [(t, f1_score(y, olasilik >= t), matthews_corrcoef(y, olasilik >= t)) for t in ESIKLER]


def en_iyi_esik(y, olasilik):
    """MCC'yi en yükselten eşik. Sadece eğitim verisinin OOF tahminleriyle seçilir."""
    egri = esik_egrisi(y, olasilik)
    return max(egri, key=lambda e: e[2])[0]
