"""Veri yükleme ve dış test kümelerinin ayrılması."""

from pathlib import Path

import numpy as np
import pandas as pd

ALT_KUMELER = ("CFTR", "KANSER", "PAH")
KIMLIK = "Variant_ID"
HEDEF = "Label"


def _oku(klasor: Path, ad: str) -> pd.DataFrame:
    yol = klasor / f"YARISMA_TRAIN_{ad}.csv"
    if not yol.exists():
        raise FileNotFoundError(f"{yol} bulunamadı. Veri dosyalarını data/ klasörüne koyun (bkz. data/README.md).")
    df = pd.read_csv(yol)
    # Kategorik sütunları sklearn'ün beklediği object tipine çevir (pandas 3 'str' tipi yerine).
    for sutun in df.columns:
        if sutun != KIMLIK and not pd.api.types.is_numeric_dtype(df[sutun]):
            df[sutun] = df[sutun].astype(object).where(df[sutun].notna(), np.nan)
    return df


def veri_yukle(klasor="data"):
    """MASTER eğitim kümesini ve alt kümeleri (CFTR, KANSER, PAH) döndürür."""
    klasor = Path(klasor)
    master = _oku(klasor, "MASTER")
    alt = {ad: _oku(klasor, ad) for ad in ALT_KUMELER}
    return master, alt


def dis_test_kumeleri(master: pd.DataFrame, alt: dict) -> dict:
    """Alt kümelerin MASTER'da OLMAYAN varyantları.

    Alt kümelerin yaklaşık üçte ikisi MASTER'da da bulunuyor. Model MASTER ile
    eğitildiği için sadece MASTER'da olmayan satırlar gerçek bir dış test olur.
    """
    egitimde = set(master[KIMLIK])
    return {ad: df[~df[KIMLIK].isin(egitimde)].reset_index(drop=True) for ad, df in alt.items()}


def ozellik_hedef(df: pd.DataFrame):
    return df.drop(columns=[KIMLIK, HEDEF]), df[HEDEF].astype(int)


def sutun_tipleri(X: pd.DataFrame):
    sayisal = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    kategorik = [c for c in X.columns if c not in sayisal]
    return sayisal, kategorik
