# Faz 6: README.md ve GitHub Hazırlığı

## Amaç
Projenin tüm teknik detaylarını, gerçek sonuçlarını, görsellerini ve değerlendirme sorularının yanıtlarını içeren profesyonel bir `README.md` hazırlamak.

## Yapılacaklar
- [x] Kök dizinde eksiksiz, akademik ve düzenli bir `README.md` oluştur. İçermesi gerekenler:
  1. Öğrenci Bilgileri: **Hüseyin Ahmet Altun** | Öğrenci No: `[OGRENCI_NO_BURAYA]`
  2. Projenin Adı ve Amacı
  3. Kullanılan Veri Seti (MNIST)
  4. Kullanılan Teknolojiler ve Kütüphaneler
  5. Model Mimarisi, Parametre Sayısı ve Eğitim Parametreleri
  6. Modelin Gerçek Test Başarı Oranı ve Kayıp Değeri (`outputs/results.json` verisinden)
  7. Oluşturulan grafiklerin Markdown ile gömülü önizlemeleri (`outputs/*.png`)
  8. **Aşama 5 Sorularının Cevapları**:
     - Görüntüleri neden normalize ettik?
     - Çıkış katmanında neden 10 nöron kullandık?
     - Softmax aktivasyon fonksiyonunun görevi nedir?
     - 60.000 eğitim örneği, 64 batch size ve 5 epoch için (son eksik batch dahil) 1 epoch iterasyon sayısı (`ceil(60000/64) = 938`) ve toplam iterasyon sayısı (`938 * 5 = 4690`) hesabı.
     - Modelin başarı oranı ve performansı artırmak için yapılabilecekler (CNN, veri artırma, LR scheduler vb.).
