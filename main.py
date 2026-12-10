"""Genetik varyant sınıflandırma: modelleri karşılaştırır, eşiği seçer, dış testte ölçer.

Kullanım:
    python main.py                 # data/ klasöründeki CSV'lerle tam çalışma
    python main.py --katman 3      # daha hızlı deneme
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src import degerlendirme as d
from src import gorseller as g
from src import modeller, veri

warnings.filterwarnings("ignore")


def tablo_md(df, sutunlar):
    satirlar = ["| " + " | ".join(sutunlar) + " |", "|" + "---|" * len(sutunlar)]
    for _, r in df.iterrows():
        satirlar.append("| " + " | ".join(
            f"{r[c]:.3f}" if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in sutunlar) + " |")
    return "\n".join(satirlar)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", default="data", help="CSV dosyalarının klasörü")
    ap.add_argument("--cikti", default="sonuclar", help="grafik ve metriklerin yazılacağı klasör")
    ap.add_argument("--katman", type=int, default=5, help="çapraz doğrulama katman sayısı")
    args = ap.parse_args()
    cikti = Path(args.cikti)
    cikti.mkdir(exist_ok=True)

    master, alt = veri.veri_yukle(args.veri)
    dis = veri.dis_test_kumeleri(master, alt)
    X, y = veri.ozellik_hedef(master)
    sayisal, kategorik = veri.sutun_tipleri(X)
    oran = float((y == 0).sum() / (y == 1).sum())
    print(f"MASTER: {X.shape[0]} varyant, {len(sayisal)} sayısal + {len(kategorik)} kategorik özellik, "
          f"%{100 * y.mean():.1f} patojenik")
    for ad, df in dis.items():
        print(f"Dış test {ad}: {len(df)} varyant (MASTER'da olmayan), %{100 * df['Label'].mean():.1f} patojenik")
    g.veri_ozeti(master, dis, cikti / "veri_ozeti.png")

    # 1) Tüm modeller: out-of-fold tahminlerle karşılaştırma
    cv = d.katlar(args.katman)
    oof, satirlar = {}, []
    print(f"\n{args.katman} katlı çapraz doğrulama:")
    for ad, model in modeller.modeller(sayisal, kategorik, oran).items():
        t0 = time.time()
        p = d.oof_olasilik(model, X, y, cv)
        oof[ad] = p
        esik = d.en_iyi_esik(y, p)
        m05, mt = d.metrikler(y, p, 0.5), d.metrikler(y, p, esik)
        satirlar.append({"Model": ad, "ROC-AUC": mt["ROC-AUC"], "PR-AUC": mt["PR-AUC"],
                         "F1 (0.5)": m05["F1"], "MCC (0.5)": m05["MCC"],
                         "Eşik": esik, "F1": mt["F1"], "MCC": mt["MCC"],
                         "Dengeli Doğruluk": mt["Dengeli Doğruluk"], "Süre (sn)": time.time() - t0})
        print(f"  {ad:<22} ROC-AUC {mt['ROC-AUC']:.3f}  PR-AUC {mt['PR-AUC']:.3f}  "
              f"MCC {m05['MCC']:.3f} -> {mt['MCC']:.3f} (eşik {esik:.2f})  [{time.time() - t0:.0f} sn]")
    tablo = pd.DataFrame(satirlar).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    tablo.to_csv(cikti / "cv_sonuclari.csv", index=False)
    g.model_karsilastirma(tablo, cikti / "model_karsilastirma.png")

    # 2) En iyi model (eşikten bağımsız ROC-AUC ile seçilir) ve karar eşiği
    en_iyi = tablo.loc[0, "Model"]
    esik = d.en_iyi_esik(y, oof[en_iyi])
    g.roc_pr(y, oof, en_iyi, cikti / "roc_pr_egrileri.png")
    g.esik_analizi(d.esik_egrisi(y, oof[en_iyi]), esik, cikti / "esik_analizi.png", en_iyi)
    print(f"\nSeçilen model: {en_iyi}, karar eşiği: {esik:.2f} (OOF MCC'yi en yükselten)")

    # 3) Tüm MASTER ile eğit, hiç görülmemiş alt küme varyantlarında ölç
    final = modeller.modeller(sayisal, kategorik, oran)[en_iyi]
    final.fit(X, y)
    dis_sonuc, dis_metrik = {}, {}
    birlesik_y, birlesik_p = [], []
    for ad, df in dis.items():
        Xd, yd = veri.ozellik_hedef(df)
        p = final.predict_proba(Xd)[:, 1]
        m = d.metrikler(yd, p, esik)
        dis_sonuc[ad] = (yd.values, (p >= esik).astype(int), m)
        dis_metrik[ad] = {"n": len(yd), **m}
        birlesik_y.append(yd.values)
        birlesik_p.append(p)
    yb, pb = np.concatenate(birlesik_y), np.concatenate(birlesik_p)
    dis_metrik["Tümü"] = {"n": len(yb), **d.metrikler(yb, pb, esik)}
    g.dis_test_matrisleri(dis_sonuc, cikti / "dis_test.png")
    onem = g.ozellik_onemi(final, X, cikti / "ozellik_onemi.png")

    print("\nDış test (eşik %.2f):" % esik)
    for ad, m in dis_metrik.items():
        print(f"  {ad:<7} n={m['n']:<4} ROC-AUC {m['ROC-AUC']:.3f}  MCC {m['MCC']:.3f}  F1 {m['F1']:.3f}  "
              f"Duyarlılık {m['Duyarlılık']:.3f}  Özgüllük {m['Özgüllük']:.3f}")

    sonuc = {"secilen_model": en_iyi, "esik": esik, "katman": args.katman, "ozellik_onemi": onem,
             "cv": tablo.to_dict(orient="records"), "dis_test": dis_metrik}
    (cikti / "metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2, default=float),
                                          encoding="utf-8")
    dis_df = pd.DataFrame([{"Küme": k, **v} for k, v in dis_metrik.items()])
    ozet = ["## Çapraz doğrulama", "", tablo_md(tablo, ["Model", "ROC-AUC", "PR-AUC", "MCC (0.5)", "Eşik", "MCC", "F1"]),
            "", f"## Dış test ({en_iyi}, eşik {esik:.2f})", "",
            tablo_md(dis_df, ["Küme", "n", "ROC-AUC", "PR-AUC", "MCC", "F1", "Duyarlılık", "Özgüllük"])]
    (cikti / "ozet.md").write_text("\n".join(ozet) + "\n", encoding="utf-8")
    print(f"\nGrafikler ve metrikler '{cikti}/' klasörüne yazıldı.")


if __name__ == "__main__":
    main()
