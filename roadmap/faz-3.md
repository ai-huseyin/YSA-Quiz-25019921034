# Faz 3: Eğitim Pipeline'ı

## Amaç
Belirlenen hiperparametrelerle (CUDA varsa GPU, yoksa CPU üzerinde) model eğitim döngüsünü kurmak ve eğitilmiş ağırlıkları kaydetmek.

## Yapılacaklar
- [x] `src/train.py`: Aşağıdaki zorunlu parametrelerle eğitim döngüsünü yaz:
  - **Device:** Otomatik CUDA / CPU seçimi
  - **Optimizer:** Adam (`lr=0.001`)
  - **Epoch:** 5
  - **Batch Size:** 64
  - **Loss Function:** `CrossEntropyLoss`
  - **Metrik:** Accuracy
- [x] Her epoch sonunda Train Loss ve Train Accuracy değerlerini terminale yazdır ve eğitim geçmişini (`history`) kaydet.
- [x] Eğitilmiş model ağırlıklarını `outputs/mnist_ysa_model.pth` olarak kaydet.
