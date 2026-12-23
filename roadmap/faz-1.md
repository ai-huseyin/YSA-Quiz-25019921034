# Faz 1: Proje İskeleti ve Veri Hazırlama

## Amaç
Projenin modüler dizin yapısını kurmak, bağımlılık ve `.gitignore` dosyalarını hazırlamak, MNIST veri setini indirip normalize etmek ve örnek görselleri kaydetmek.

## Yapılacaklar
- [x] Modüler klasör yapısını kur: `src/`, `outputs/`, `roadmap/`, `requirements.txt`, `.gitignore`.
- [x] `.gitignore` dosyasında `__pycache__/`, `data/`, `.venv/`, `*.pyc`, `.env` vb. gereksiz/hassas dosyaları hariç tut.
- [x] `src/data_loader.py`: MNIST veri setini indir/yükle, `ToTensor()` ve MNIST ortalama/standart sapmasıyla (`Normalize((0.1307,), (0.3081,))`) normalize et.
- [x] Eğitim ve test veri boyutlarını terminale yazdır.
- [x] Veri setinden 5 örnek görüntüyü etiketleriyle birlikte 300 DPI çözünürlükte `outputs/sample_digits.png` olarak kaydet.
