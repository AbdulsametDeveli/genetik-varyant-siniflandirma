# Veri

Veri seti yarışma kapsamında verildiği için bu depoda paylaşılmıyor.
Çalıştırmak için şu dört dosyayı bu klasöre koyun:

```
data/
  YARISMA_TRAIN_MASTER.csv   2931 varyant (ana eğitim kümesi)
  YARISMA_TRAIN_CFTR.csv      111 varyant
  YARISMA_TRAIN_KANSER.csv    388 varyant
  YARISMA_TRAIN_PAH.csv       372 varyant
```

Her satır bir genetik varyant: `Variant_ID`, `Label` (1 = patojenik, 0 = benign)
ve anonimleştirilmiş 351 özellik (`AL_*` 334 sayısal, `EK_*` 9 sayısal,
`CAT_*` 6 ve `AA_*` 2 kategorik).
