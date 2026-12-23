# Faz 4: Test, Görselleştirme ve Metrik Kaydı

## Amaç
Eğitilen modeli test setinde değerlendirmek, yüksek çözünürlüklü (300 DPI) grafikleri üretmek, metrikleri JSON olarak kaydetmek ve `main.py` orkestrasyonunu tamamlamak.

## Yapılacaklar
- [x] `src/evaluate.py`: Modeli test veri setinde değerlendir, Test Accuracy ve Test Loss değerlerini yazdır.
- [x] Eğitim doğruluk ve kayıp grafiklerini 300 DPI olarak `outputs/training_curves.png` dosyasına kaydet.
- [x] Test setinden 5 farklı görüntü seçerek gerçek etiket, tahmin ve Softmax güven skorunu (%) (doğrular yeşil, yanlışlar kırmızı) `outputs/test_predictions.png` olarak kaydet.
- [x] Test seti için Confusion Matrix (Hata Matrisi) grafiğini 300 DPI olarak `outputs/confusion_matrix.png` dosyasına kaydet.
- [x] Tüm eğitim/test sonuçlarını ve model parametre özetini `outputs/results.json` dosyasına kaydet.
- [x] `main.py` ile veri yükleme, eğitim, değerlendirme ve görselleştirme adımlarını tek komutta çalıştırılabilir hale getir.
