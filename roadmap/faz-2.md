# Faz 2: YSA Model Mimarisi

## Amaç
Modern, düzenli ve katmanlı bir Çok Katmanlı Algılayıcı (MLP) mimarisini PyTorch ile tanımlamak ve parametre özetini sunmak.

## Yapılacaklar
- [x] `src/model.py`: Giriş katmanı (`Flatten` 784), 3 gizli katman (`256 → 128 → 64`, her birinde `ReLU` + `BatchNorm1d` + `Dropout(0.2)`), 10 nöronlu çıkış katmanı.
- [x] İleri yayılımda eğitim için `logits`, tahmin/olasılık için `Softmax` aktivasyonu sağlayan temiz bir model sınıfı yaz (`forward` ve `predict_proba` / `predict`).
- [x] Model mimarisini ve toplam/eğitilebilir parametre sayılarını terminale düzenli tablo şeklinde yazdır.
