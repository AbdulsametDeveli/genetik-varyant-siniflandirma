# Genetik Varyant Sınıflandırma

Genetik varyantların **patojenik** (hastalık ilişkili) mi yoksa **benign**
(zararsız) mı olduğunu 351 anonim özellikten tahmin eden makine öğrenmesi
projesi. Yedi model aynı koşullarda karşılaştırılır, karar eşiği sadece eğitim
verisiyle seçilir ve seçilen model, eğitimde **hiç görülmemiş** üç hastalık
grubunun (CFTR, kanser, PAH) varyantlarında test edilir.

![Model karşılaştırması](sonuclar/model_karsilastirma.png)

## Sonuçlar

**Eğitim verisi (MASTER, 2931 varyant), 5 katlı tabakalı çapraz doğrulama:**

| Model | ROC-AUC | PR-AUC | MCC (eşik 0.5) | Seçilen eşik | MCC | F1 |
|---|---|---|---|---|---|---|
| **LightGBM** | **0.850** | **0.926** | 0.548 | 0.51 | **0.553** | 0.882 |
| XGBoost | 0.847 | 0.926 | 0.544 | 0.35 | 0.551 | 0.895 |
| Gradient Boosting | 0.846 | 0.925 | 0.512 | 0.54 | 0.519 | 0.887 |
| HistGradientBoosting | 0.845 | 0.920 | 0.541 | 0.38 | 0.551 | 0.894 |
| Random Forest | 0.841 | 0.922 | 0.490 | 0.56 | 0.523 | 0.873 |
| MLP (sinir ağı) | 0.828 | 0.912 | 0.489 | 0.51 | 0.492 | 0.881 |
| Lojistik regresyon | 0.810 | 0.906 | 0.447 | 0.44 | 0.466 | 0.846 |

**Dış test: MASTER'da bulunmayan alt küme varyantları (LightGBM, eşik 0.51):**

| Hastalık grubu | n | ROC-AUC | MCC | F1 | Duyarlılık | Özgüllük |
|---|---|---|---|---|---|---|
| CFTR | 34 | 0.955 | 0.647 | 0.824 | 0.824 | 0.824 |
| Kanser | 142 | 0.919 | 0.574 | 0.711 | 0.956 | 0.660 |
| PAH | 117 | 0.792 | 0.481 | 0.810 | 0.941 | 0.469 |
| **Tümü** | **293** | **0.873** | **0.565** | **0.773** | **0.931** | **0.620** |

![Dış test karmaşıklık matrisleri](sonuclar/dis_test.png)

### Bulgular

- **Gradyan artırmalı ağaçlar** (LightGBM, XGBoost, HistGradientBoosting) en iyi
  sonucu veriyor. Aralarındaki fark küçük. Sinir ağı ve lojistik regresyon geride kalıyor.
- Model dış testte de genelleşiyor (ROC-AUC 0.87). Ama **patojenik varyantları
  yakalamada** (duyarlılık %93) **benign olanları ayırmaktan** (özgüllük %62) çok
  daha iyi. Bunun nedeni eğitim verisinin %73'ünün patojenik olması, dış test
  kümelerinde bu oranın %32–58'e düşmesi.
- En zor grup **PAH**: benign varyantların yarısından fazlası patojenik sanılıyor.
  Gruba özel eşik ya da gruba özel ek veri bu açığı kapatmak için ilk adım olur.
- Eksik değeri kendisi işleyen modellerle (XGBoost, LightGBM, HistGB) eksik
  değerleri doldurmak arasında belirgin fark yok. Eksikliğin kendisi bilgi
  taşıyabileceği için doldurmalı modellere "eksik mi?" gösterge sütunları eklendi.

![SHAP özeti](sonuclar/ozellik_onemi.png)

`EK_7`, `AA_1` sütununun `R` (arginin) olması ve `EK_2` modelin kararını en
çok etkileyen özellikler.

## Yöntem

1. **Ön işleme.** 343 sayısal ve 8 kategorik özellik var. 351 sütunun hepsinde
   eksik değer bulunuyor, 165'inde bu oran %50'nin üstünde. Kategorik sütunlar
   one-hot kodlanıyor. Sayısal sütunlar ağaç modellerinde NaN olarak bırakılıyor,
   diğer modellerde medyanla dolduruluyor ve ölçekleniyor. Tüm adımlar bir
   `Pipeline` içinde olduğu için her katmanda sadece eğitim kısmından öğreniliyor.
2. **Sınıf dengesizliği.** `class_weight="balanced"` / `scale_pos_weight` kullanıldı.
   Başarı ölçütü olarak doğruluk yerine **MCC**, **ROC-AUC** ve **PR-AUC**
   raporlanıyor.
3. **Model seçimi.** Her model için 5 katlı çapraz doğrulamadan *out-of-fold*
   tahminler alınıyor. Model, eşikten bağımsız olan ROC-AUC ile seçiliyor.
4. **Karar eşiği.** 0.5 yerine, out-of-fold tahminlerde MCC'yi en yükselten eşik
   kullanılıyor ([eşik analizi](sonuclar/esik_analizi.png)).
5. **Dış test.** CFTR, kanser ve PAH dosyalarındaki varyantların yaklaşık üçte
   ikisi MASTER'da da var. Bunlarla test etmek, modelin ezberlediği veriyle test
   etmek olur. Bu yüzden sadece MASTER'da **olmayan** 293 varyant dış test
   olarak kullanılıyor.

## Çalıştırma

```bash
pip install -r requirements.txt
# veri dosyalarını data/ klasörüne koy (bkz. data/README.md)
python main.py              # ~4 dk; grafikler ve metrikler sonuclar/ altına yazılır
python main.py --katman 3   # daha hızlı deneme
```

Veri seti bir yarışma kapsamında verildiği için depoda yer almıyor.

## Proje yapısı

```
main.py                  uçtan uca çalıştırma
src/veri.py              veri yükleme, dış test kümelerinin ayrılması
src/modeller.py          7 model ve ön işleme pipeline'ları
src/degerlendirme.py     çapraz doğrulama, metrikler, eşik seçimi
src/gorseller.py         grafikler, SHAP
notebooks/               ilk keşif çalışması (tek train/test bölmesiyle)
sonuclar/                üretilen grafikler, metrikler.json, cv_sonuclari.csv
```
