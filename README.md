# MNIST El Yazısı Rakam Tanıma — Yapay Sinir Ağı (YSA / MLP) Projesi

## Öğrenci Bilgileri
- **Ad Soyad:** Hüseyin Ahmet Altun
- **Öğrenci No:** `25019921034`

---

## Projenin Amacı
Bu projede, PyTorch kullanılarak çok katmanlı bir Yapay Sinir Ağı (Çok Katmanlı Algılayıcı — MLP) tasarlanmış ve MNIST el yazısı rakam veri seti üzerinde eğitilerek test edilmiştir. Eğitim ve test süreci sabit rastgelelik tohumu (`seed=42`) ile tekrarlanabilir hale getirilmiş; eğitim eğrileri, örnek tahminler, hata matrisi, hatalı tahmin analizi ve sınıf bazlı metrik raporu otomatik olarak üretilmiştir.

---

## Kullanılan Veri Seti
- **Veri Seti:** MNIST (Modified National Institute of Standards and Technology)
- **Eğitim Seti:** 60.000 adet 28×28 piksel gri tonlamalı el yazısı rakam görüntüsü
- **Test Seti:** 10.000 adet 28×28 piksel gri tonlamalı el yazısı rakam görüntüsü
- **Sınıf Sayısı:** 10 (0–9 arası rakamlar)
- **Ön İşleme:** `ToTensor()` ve MNIST veri setinin küresel ortalama/standart sapması ile `Normalize((0.1307,), (0.3081,))`

---

## Kullanılan Teknolojiler ve Kütüphaneler
- **Python 3.12**
- **PyTorch & Torchvision:** Model tanımı, eğitim, veri yükleme ve çıkarım
- **NumPy:** Sayısal işlemler ve sabit seed yönetimi
- **Matplotlib:** Eğitim grafikleri, örnek görseller ve hata matrisi görselleştirmesi
- **Scikit-learn:** `confusion_matrix` ve sınıf bazlı `classification_report` hesaplaması

---

## Model Mimarisi ve Eğitim Parametreleri

### Model Mimarisi (`MNISTMLP`)
- **Giriş Katmanı:** `Flatten()` (28×28 → 784 özellik)
- **1. Gizli Katman:** `Linear(784, 256)` → `ReLU()` → `BatchNorm1d(256)` → `Dropout(0.2)`
- **2. Gizli Katman:** `Linear(256, 128)` → `ReLU()` → `BatchNorm1d(128)` → `Dropout(0.2)`
- **3. Gizli Katman:** `Linear(128, 64)` → `ReLU()` → `BatchNorm1d(64)` → `Dropout(0.2)`
- **Çıkış Katmanı:** `Linear(64, 10)` (Eğitimde ham `logits`, tahminde `Softmax`)

### Parametre Sayısı
- **Toplam Parametre:** `243,658`
- **Eğitilebilir Parametre:** `243,658`

### Eğitim Hiperparametreleri
| Parametre | Değer |
| :--- | :--- |
| **Cihaz (Device)** | Otomatik CUDA / CPU (`cpu`) |
| **Optimizer** | Adam (`lr = 0.001`) |
| **Loss Fonksiyonu** | `CrossEntropyLoss` |
| **Epoch Sayısı** | 5 |
| **Batch Size** | 64 |
| **Rastgelelik Tohumu (Seed)** | `42` (`torch.manual_seed(42)`, `np.random.seed(42)`) |

---

## Gerçek Eğitim ve Test Sonuçları

| Epoch | Train Loss | Train Accuracy |
| :---: | :---: | :---: |
| 1 | 0.3051 | %91.43 |
| 2 | 0.1649 | %95.05 |
| 3 | 0.1403 | %95.75 |
| 4 | 0.1212 | %96.29 |
| 5 | 0.1095 | %96.67 |

- **Test Loss:** `0.0718`
- **Test Accuracy:** **`%97.75`** (`9775 / 10000` doğru tahmin)
- Sınıf bazlı Precision, Recall ve F1 skorları [outputs/classification_report.txt](outputs/classification_report.txt) dosyasında, tüm metrikler ise [outputs/results.json](outputs/results.json) dosyasında kayıtlıdır.

---

## Görseller ve Hata Analizi

### 1. Veri Setinden Örnek Rakamlar
![Örnek Rakamlar](outputs/sample_digits.png)

### 2. Eğitim Kayıp ve Doğruluk Eğrileri
![Eğitim Eğrileri](outputs/training_curves.png)

### 3. Test Seti Örnek Tahminleri
![Test Tahminleri](outputs/test_predictions.png)

### 4. Hata Matrisi (Confusion Matrix)
![Hata Matrisi](outputs/confusion_matrix.png)

### 5. Hatalı Tahmin Analizi
![Yanlış Sınıflandırılan Rakamlar](outputs/misclassified_digits.png)

#### Model En Çok Hangi Rakamları Karıştırıyor?
Hata matrisi ve `outputs/results.json` incelendiğinde modelin test setinde en sık karıştırdığı rakam çiftleri şunlardır:
- **4 → 9 (14 kez)** ve **9 → 4 (10 kez):** Üst kısmı kapalı veya eğik yazılmış `4` rakamları ile alt gövdesi açık kalan `9` rakamları yapısal olarak birbirine çok benzemektedir.
- **2 → 7 (13 kez):** Alt kıvrımı belirgin olmayan el yazısı `2` rakamları `7` olarak tahmin edilebilmektedir.
- **6 → 5 (9 kez)** ve **6 → 4 (8 kez):** Üst çizgisi kısa veya gövdesi açık yazılan `6` rakamları `5` ve `4` ile karışabilmektedir.

---

## Değerlendirme (Aşama 5) Sorularının Cevapları

1. **Görüntüleri neden normalize ettik?**  
   Ham piksel değerleri `[0, 255]` veya `[0, 1]` aralığındadır. Veri setinin ortalamasını (`0.1307`) çıkarıp standart sapmasına (`0.3081`) bölerek girdi dağılımını sıfır ortalama ve birim varyansa yaklaştırdık. Bu işlem gradyanların daha dengeli akmasını sağlar, ağırlık güncellemelerini kararlı hale getirir ve modelin daha hızlı yakınsamasına yardımcı olur.

2. **Çıkış katmanında neden 10 nöron kullandık?**  
   MNIST veri seti `0` ile `9` arasında toplam 10 farklı rakam sınıfından oluşmaktadır. Çok sınıflı sınıflandırma probleminde modelin her bir sınıf için ayrı bir skor (`logit`) üretebilmesi için çıkış katmanında sınıf sayısı kadar, yani 10 nöron kullanılır.

3. **Softmax aktivasyon fonksiyonunun görevi nedir?**  
   Çıkış katmanından gelen ham skorları (`logits`) $[0, 1]$ aralığına dönüştürür ve tüm sınıflara ait değerlerin toplamını `1.0` yapacak şekilde olasılık dağılımına çevirir. Böylece modelin her sınıf için tahmin güven yüzdesi doğrudan yorumlanabilir. (Eğitim sırasında `CrossEntropyLoss` içinde log-softmax dahili olarak uygulandığından `forward` metodu ham `logits` döndürür; tahmin aşamasında `predict_proba` ile `Softmax` uygulanır.)

4. **60.000 eğitim örneği, 64 batch size ve 5 epoch için iterasyon sayısı hesabı:**  
   - 1 epoch içindeki iterasyon (batch) sayısı (son eksik batch dahil):  
     `ceil(60000 / 64) = ceil(937.5) = 938 iterasyon`  
   - 5 epoch için toplam iterasyon sayısı:  
     `938 × 5 = 4690 iterasyon`

5. **Modelin başarı oranı ve performansını artırmak için neler yapılabilir?**  
   - Piksel komşuluklarını ve uzamsal özellikleri koruyan **Evrişimli Sinir Ağları (CNN)** mimarisi kullanmak,
   - Küçük döndürme, kaydırma ve ölçekleme içeren **Veri Artırma (Data Augmentation)** uygulamak,
   - Eğitim ilerledikçe öğrenme oranını azaltan **Learning Rate Scheduler** (`StepLR` veya `CosineAnnealingLR`) eklemek,
   - Daha fazla epoch ve doğrulama seti (validation split) ile **Early Stopping** kullanmak.

---

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```
