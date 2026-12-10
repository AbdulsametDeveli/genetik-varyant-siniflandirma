"""Sonuç grafikleri."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "font.size": 10,
})
MAVI, TURUNCU, GRI = "#2a6fdb", "#e8743b", "#8a8f98"


def veri_ozeti(master, dis, yol):
    fig, eksen = plt.subplots(1, 2, figsize=(12, 4))
    adlar = ["MASTER (eğitim)"] + [f"{a} (dış test)" for a in dis]
    pozitif = [master["Label"].sum()] + [df["Label"].sum() for df in dis.values()]
    negatif = [(master["Label"] == 0).sum()] + [(df["Label"] == 0).sum() for df in dis.values()]
    x = np.arange(len(adlar))
    eksen[0].bar(x, negatif, color=MAVI, label="Benign (0)")
    eksen[0].bar(x, pozitif, bottom=negatif, color=TURUNCU, label="Patojenik (1)")
    for i, (n, p) in enumerate(zip(negatif, pozitif)):
        eksen[0].text(i, n + p, f"%{100 * p / (n + p):.0f} patojenik", ha="center", va="bottom", fontsize=9)
    eksen[0].set_xticks(x, adlar, rotation=12)
    eksen[0].set_ylabel("Varyant sayısı")
    eksen[0].set_title("Sınıf dağılımı")
    eksen[0].legend()

    eksik = master.drop(columns=["Variant_ID", "Label"]).isna().mean() * 100
    eksen[1].hist(eksik, bins=40, color=GRI, edgecolor="white")
    eksen[1].set_xlabel("Eksik değer oranı (%)")
    eksen[1].set_ylabel("Sütun sayısı")
    eksen[1].set_title(f"Eksik veri: {int((eksik > 0).sum())}/{len(eksik)} sütunda eksik değer var")
    fig.savefig(yol)
    plt.close(fig)


def model_karsilastirma(tablo, yol):
    metrikler = ["ROC-AUC", "PR-AUC", "MCC"]
    tablo = tablo.sort_values("ROC-AUC")
    fig, eksen = plt.subplots(figsize=(10, 0.55 * len(tablo) + 1.5))
    y = np.arange(len(tablo))
    h = 0.27
    renkler = [MAVI, TURUNCU, GRI]
    for i, (m, r) in enumerate(zip(metrikler, renkler)):
        eksen.barh(y + (i - 1) * h, tablo[m], height=h, color=r, label=m)
        for yy, v in zip(y, tablo[m]):
            eksen.text(v + 0.005, yy + (i - 1) * h, f"{v:.3f}", va="center", fontsize=8)
    eksen.set_yticks(y, tablo["Model"])
    eksen.set_xlim(0, 1.08)
    eksen.set_title("5 katlı çapraz doğrulama (MASTER) — MCC her modelin kendi eşiğiyle", pad=28)
    eksen.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.savefig(yol)
    plt.close(fig)


def roc_pr(y, oof, en_iyi, yol):
    fig, eksen = plt.subplots(1, 2, figsize=(12, 5))
    for ad, p in oof.items():
        kalin = 2.6 if ad == en_iyi else 1.1
        fpr, tpr, _ = roc_curve(y, p)
        kes, duy, _ = precision_recall_curve(y, p)
        eksen[0].plot(fpr, tpr, lw=kalin, label=ad)
        eksen[1].plot(duy, kes, lw=kalin, label=ad)
    eksen[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    eksen[0].set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı", title="ROC eğrileri (OOF)")
    eksen[1].set(xlabel="Duyarlılık", ylabel="Kesinlik", title="Kesinlik-Duyarlılık eğrileri (OOF)")
    eksen[0].legend(fontsize=8)
    fig.savefig(yol)
    plt.close(fig)


def esik_analizi(egri, secilen, yol, model_adi):
    t, f1, mcc = zip(*egri)
    fig, eksen = plt.subplots(figsize=(8, 4.5))
    eksen.plot(t, f1, color=MAVI, label="F1")
    eksen.plot(t, mcc, color=TURUNCU, label="MCC")
    eksen.axvline(0.5, color=GRI, ls=":", label="varsayılan eşik 0.5")
    eksen.axvline(secilen, color="black", ls="--", label=f"seçilen eşik {secilen:.2f}")
    eksen.set(xlabel="Karar eşiği", ylabel="Skor", title=f"Eşik analizi — {model_adi} (OOF tahminleri)")
    eksen.legend()
    fig.savefig(yol)
    plt.close(fig)


def dis_test_matrisleri(sonuclar, yol):
    fig, eksen = plt.subplots(1, len(sonuclar), figsize=(4.4 * len(sonuclar), 4))
    fig.subplots_adjust(wspace=0.45)
    for k, (ax, (ad, (y, tahmin, m))) in enumerate(zip(np.atleast_1d(eksen), sonuclar.items())):
        cm = confusion_matrix(y, tahmin, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Benign", "Patojenik"])
        ax.set_yticks([0, 1], ["Benign", "Patojenik"])
        ax.set_xlabel("Tahmin")
        if k == 0:
            ax.set_ylabel("Gerçek")
        ax.grid(False)
        ax.set_title(f"{ad} (n={len(y)})\nMCC {m['MCC']:.2f} · ROC-AUC {m['ROC-AUC']:.2f}", fontsize=10)
    fig.suptitle("Dış test: MASTER'da olmayan varyantlar", y=1.03)
    fig.savefig(yol)
    plt.close(fig)


def ozellik_onemi(model, X, yol, en_fazla=20):
    """En iyi model için SHAP özeti; SHAP desteklemezse permütasyon önemi."""
    on, tahminci = model.named_steps["on"], model.named_steps["model"]
    Xd = on.transform(X)
    adlar = on.get_feature_names_out()
    adlar = [a.split("__", 1)[-1] for a in adlar]
    try:
        import shap
        aciklayici = shap.TreeExplainer(tahminci)
        degerler = aciklayici.shap_values(Xd)
        if isinstance(degerler, list):
            degerler = degerler[1]
        if getattr(degerler, "ndim", 2) == 3:
            degerler = degerler[:, :, 1]
        plt.figure()
        shap.summary_plot(degerler, Xd, feature_names=adlar, max_display=en_fazla, show=False)
        plt.title("SHAP: modelin kararını en çok etkileyen özellikler")
        plt.savefig(yol)
        plt.close("all")
        return "SHAP"
    except Exception:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(tahminci, Xd, model.predict(X), n_repeats=5, random_state=42, n_jobs=-1)
        sira = np.argsort(r.importances_mean)[::-1][:en_fazla][::-1]
        fig, eksen = plt.subplots(figsize=(8, 0.35 * en_fazla + 1))
        eksen.barh([adlar[i] for i in sira], r.importances_mean[sira], color=MAVI)
        eksen.set_title("Permütasyon önemi")
        fig.savefig(yol)
        plt.close(fig)
        return "permütasyon"
