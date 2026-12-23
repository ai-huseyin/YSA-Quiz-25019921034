# Faz 7: Tekrarlanabilirlik ve Hata Analizi (Fark Yaratan Dokunuş)

## Amaç
Eğitim ve değerlendirme sürecini sabit rastgelelik tohumu (seed) ile tekrarlanabilir hale getirmek, yanlış sınıflandırılan örnekleri görselleştirmek ve sınıf bazlı metrik raporu üretmek.

## Yapılacaklar
- [x] **Sabit Seed (Reproducibility):** `src/train.py` ve `main.py` içine `torch.manual_seed(42)` ve `numpy.random.seed(42)` ekle. Böylece hoca kodu kendi bilgisayarında çalıştırdığında birebir aynı sonuçları alır.
- [x] **Hatalı Tahmin Analizi:** `src/evaluate.py` içine modelin test setinde **yanlış tahmin ettiği** 5 rakamı (Gerçek Etiket vs. Yanlış Tahmin ve Güven Skoru) görselleştiren bir fonksiyon ekle ve `outputs/misclassified_digits.png` olarak kaydet.
- [x] **Sınıf Bazlı Rapor:** `scikit-learn` `classification_report` çıktısını (0-9 arası her rakamın Precision/Recall/F1 skoru) terminale yazdır ve `outputs/classification_report.txt` olarak kaydet.
- [x] `README.md` içine `outputs/misclassified_digits.png` görselini ve kısa bir "Model En Çok Hangi Rakamları Karıştırıyor?" yorumu ekle.
