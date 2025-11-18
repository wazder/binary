# 🧠 EEG Sınıflandırma Sistemi - ROADMAP

Post-Stroke hasta EEG verilerini 5 farklı sınıfa ayıran makine öğrenmesi sistemi.

## 📋 İçindekiler
1. [Sistem Gereksinimleri](#sistem-gereksinimleri)
2. [Kurulum](#kurulum)
3. [Kullanım Adımları](#kullanım-adımları)
4. [Sistem Mimarisi](#sistem-mimarisi)
5. [Performans İpuçları](#performans-ipuçları)
6. [Sorun Giderme](#sorun-giderme)

---

## 🖥️ Sistem Gereksinimleri

### Donanım
- **İşlemci**: Apple M2 veya üzeri (Intel işlemciler de desteklenir)
- **RAM**: Minimum 8GB (önerilen: 16GB)
- **Disk**: En az 2GB boş alan

### Yazılım
- **İşletim Sistemi**: macOS 12.0+ (Monterey veya üzeri)
- **Python**: 3.8 veya üzeri
- **pip**: Python paket yöneticisi

---

## 🚀 Kurulum

### Adım 1: Python Kurulumu Kontrolü

Terminal'i açın ve Python versiyonunuzu kontrol edin:

```bash
python3 --version
```

Eğer Python yoksa, Homebrew ile kurun:

```bash
# Homebrew kurulumu (eğer yoksa)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Python kurulumu
brew install python3
```

### Adım 2: Gerekli Kütüphaneleri Yükleyin

Proje klasörüne gidin:

```bash
cd /Users/wazder/Documents/GitHub/binary
```

**Önemli**: Virtual environment'ı aktive edin:

```bash
source venv/bin/activate
```

Gerekli Python kütüphanelerini yükleyin (zaten yüklü):

```bash
pip3 install -r requirements.txt
```

Veya pre-compiled binary paketleri kullanın (önerilen):

```bash
pip3 install numpy pandas scikit-learn --only-binary :all:
```

### Adım 3: Kurulum Kontrolü

Kurulumun başarılı olduğunu kontrol edin:

```bash
source venv/bin/activate  # Virtual environment'ı aktive et
python3 test_setup.py
```

Çıktı: `✅ TÜM KONTROLLER BAŞARILI!`

---

## 📊 Dataset Bilgisi

- **Toplam Kayıt**: 7,000 EEG ölçümü
- **Özellik Boyutu**: 512 (her kayıtta 512 EEG değeri)
- **Sınıf Sayısı**: 5 (Post-stroke hastalarının 5 farklı kelimeye tepkisi)
- **Sınıf Dağılımı**:
  - Sınıf 0: 280 kayıt (%4)
  - Sınıf 1: 2,000 kayıt (%28.6)
  - Sınıf 2: 720 kayıt (%10.3)
  - Sınıf 3: 2,000 kayıt (%28.6)
  - Sınıf 4: 2,000 kayıt (%28.6)

---

## 📊 Kullanım Adımları

### 🔍 Adım 1: Veri Analizi (Opsiyonel)

Dataset'inizin yapısını anlamak için analiz scriptini çalıştırın:

```bash
python3 analyze_data.py
```

**Çıktı**: 
- Dataset'teki toplam örnek sayısı
- Her sınıfa ait örnek sayıları
- EEG özellik boyutu
- Sınıf dağılımı

**Süre**: ~2-3 dakika (152,696 satır için)

---

### 🎯 Adım 2: Model Eğitimi

EEG sınıflandırma modelini eğitin:

```bash
source venv/bin/activate  # Virtual environment'ı aktive et
python3 model_train.py
```

**İnteraktif Seçenekler**:

1. **Model Tipi Seçimi**:
   ```
   1. Random Forest (Test doğruluğu: ~65-70%)
   2. Logistic Regression (Çok hızlı, ~60-65%)
   ```
   **Öneri**: Random Forest seçin (1) - Enter'a basın

2. **Veri Miktarı**:
   ```
   Maksimum örnek sayısı [varsayılan: 70000]: 
   ```
   - Dataset'te toplam **7,000 kayıt** var
   - Hepsini kullanmak için Enter'a basın (default alır)
   - **Not**: 70000 yazarsanız da 7000 yüklenir (max bu kadar)

**Eğitim Süresi**:
- 7,000 kayıt + Random Forest: ~30-60 saniye
- 7,000 kayıt + Logistic Regression: ~10-20 saniye

**Çıktılar**:
- `eeg_model_random_forest.pkl` veya `eeg_model_logistic_regression.pkl`
- Test doğruluk skoru
- Confusion matrix
- Sınıf bazlı performans metrikleri

**Örnek Çıktı**:
```
📊 Model Performansı:
   Eğitim Doğruluğu: 91.98%
   Test Doğruluğu: 67.71%

📋 Sınıf Bazlı Performans:
              precision    recall  f1-score   support
   Sınıf 0       1.00      0.21      0.35        56
   Sınıf 1       0.68      0.75      0.71       400
   ...

   📊 Sınıf dağılımı:
      Sınıf 0: 280 örnek (%4)
      Sınıf 1: 2000 örnek (%28.6)
      Sınıf 2: 720 örnek (%10.3)
      Sınıf 3: 2000 örnek (%28.6)
      Sınıf 4: 2000 örnek (%28.6)
```

---

### 🔮 Adım 3: Tahmin Yapma

Eğitilmiş model ile yeni EEG verilerini sınıflandırın:

```bash
source venv/bin/activate  # Virtual environment'ı aktive et
python3 predict.py
```

**İnteraktif Mod Seçenekleri**:

#### Seçenek A: CSV'den Toplu Tahmin

1. Mod seçin: `1`
2. Kaç örnek test edilsin: `10` (veya istediğiniz sayı)
3. Sonuçları inceleyin

**Örnek Çıktı**:
```
📊 TOPLU TAHMİN SONUÇLARI
#     Tahmin          Gerçek          Doğru?    Güven
1     Kelime 1        Kelime 1        ✓         92.3%
2     Kelime 2        Kelime 2        ✓         88.7%
3     Kelime 3        Kelime 1        ✗         65.4%
...
✅ Doğruluk Oranı: 8/10 (80.00%)
```

#### Seçenek B: Manuel EEG Verisi

1. Mod seçin: `2`
2. EEG verisini Python list formatında girin
3. Detaylı tahmin sonuçlarını görün

**Örnek Giriş**:
```python
[3, 3, 2, 1, 3, 3, 1, 1, 3, 2, 1, 2, 3, 2, 1, 3, 4, 2, ...]
```

**Örnek Çıktı**:
```
🎯 TAHMİN SONUCU
🏆 Tahmin Edilen Sınıf: Kelime 1 (Sınıf 0)
📊 Güven Skoru: 92.34%

📈 Tüm Sınıflar İçin Olasılıklar:
  Kelime 1     │████████████████████████████████████████│ 92.34% ← Tahmin
  Kelime 2     │███░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░│  4.12%
  Kelime 3     │█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░│  2.01%
  Kelime 4     │█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░│  0.98%
  Kelime 5     │░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░│  0.55%
```

---

## 🏗️ Sistem Mimarisi

### Dosya Yapısı

```
binary/
├── 5 Essential Words For Post-Stroke Patient EEG Dataset.csv  # Dataset
├── analyze_data.py                # Veri analiz scripti
├── model_train.py                 # Model eğitim scripti
├── predict.py                     # Tahmin scripti
├── requirements.txt               # Python bağımlılıkları
├── ROADMAP.md                     # Bu dosya
└── eeg_model_*.pkl                # Eğitilmiş model dosyaları (eğitimden sonra)
```

### Veri Akışı

```
CSV Dataset
    ↓
[analyze_data.py] → Veri keşfi ve analiz
    ↓
[model_train.py] → Model eğitimi
    ↓
Eğitilmiş Model (.pkl)
    ↓
[predict.py] → Yeni veri tahminleri
```

### Model Detayları

#### Random Forest Konfigürasyonu
```python
- n_estimators: 50 ağaç
- max_depth: 10
- min_samples_split: 10
- min_samples_leaf: 5
- n_jobs: -1 (tüm CPU core'ları)
```

#### Logistic Regression Konfigürasyonu
```python
- max_iter: 500
- multi_class: multinomial
- solver: lbfgs
- n_jobs: -1
```

### Veri İşleme Pipeline

1. **Veri Yükleme**: CSV chunk'lar halinde okunur (RAM optimizasyonu)
2. **Ön İşleme**: String'ler numpy array'e dönüştürülür
3. **Normalizasyon**: StandardScaler ile özellikler normalize edilir
4. **Eğitim/Test Bölme**: 80/20 stratified split
5. **Model Eğitimi**: Seçilen algoritma ile eğitim
6. **Değerlendirme**: Accuracy, precision, recall, F1-score

---

## ⚡ Performans İpuçları

### M2 Air 8GB RAM için Optimizasyon

1. **Örnek Sayısını Ayarlayın**:
   - Hızlı test: 10,000 örnek
   - Dengeli: 50,000 örnek
   - Maksimum doğruluk: 70,000 örnek

2. **Model Seçimi**:
   - **Random Forest**: Daha iyi doğruluk, daha fazla RAM kullanır
   - **Logistic Regression**: Çok hızlı, minimal RAM

3. **RAM İzleme**:
   ```bash
   # Activity Monitor'da Python sürecini izleyin
   # Veya terminal'de:
   top -pid $(pgrep -n Python)
   ```

4. **Diğer Uygulamaları Kapatın**:
   - Chrome, Safari gibi RAM-yoğun uygulamaları kapatın
   - Sadece Terminal ve gerekli uygulamalar açık olsun

### Hızlandırma İpuçları

1. **Paralel İşleme**: M2'nin tüm core'larını kullanın (otomatik)
2. **Veri Caching**: Küçük dataset'lerde tüm veriyi RAM'de tutun
3. **Model Seçimi**: İlk denemeler için Logistic Regression kullanın

---

## 🔧 Sorun Giderme

### Problem: "ModuleNotFoundError: No module named 'sklearn'"

**Çözüm**:
```bash
pip3 install scikit-learn pandas numpy
```

### Problem: "MemoryError" veya Sistem Donması

**Çözüm**:
1. Örnek sayısını azaltın: `30000` veya `40000`
2. Logistic Regression kullanın (daha hafif)
3. Diğer uygulamaları kapatın

### Problem: "Model dosyası bulunamadı"

**Çözüm**:
```bash
# Önce model eğitimi yapın
python3 model_train.py
```

### Problem: Düşük Model Doğruluğu (<70%)

**Çözüm**:
1. Daha fazla örnek ile eğitin (70,000+)
2. Random Forest kullanın
3. Dataset'in dengeli dağılımını kontrol edin:
   ```bash
   python3 analyze_data.py
   ```

### Problem: Eğitim Çok Yavaş

**Çözüm**:
1. Örnek sayısını azaltın (30,000 - 50,000)
2. Logistic Regression kullanın
3. `n_estimators` değerini azaltın (model_train.py'de 50 → 30)

---

## 📈 Beklenen Performans

### Doğruluk Metrikleri (7,000 örnek - TÜM dataset)

| Model | Eğitim Doğruluğu | Test Doğruluğu | Eğitim Süresi |
|-------|------------------|----------------|---------------|
| Random Forest | ~92% | ~65-70% | 30-60 saniye |
| Logistic Regression | ~70-75% | ~60-65% | 10-20 saniye |

**Not**: Test doğruluğu eğitimden düşük çünkü dataset dengesiz (sınıf 0 sadece %4). Balanced dataset ile %80+ doğruluk mümkün.

### M2 Air 8GB RAM Kullanımı

| Aşama | RAM Kullanımı | CPU Kullanımı | Süre |
|-------|---------------|---------------|------|
| Veri Yükleme | ~500 MB | 20-30% | 2-3 saniye |
| Model Eğitimi | ~1-2 GB | 80-100% | 30-60 saniye |
| Tahmin | ~500 MB | 20-40% | <1 saniye |

**Not**: 7,000 kayıt ile RAM kullanımı çok düşük. M2 Air 8GB rahatlıkla idare eder.

---

## 🎓 Sınıf Açıklamaları

Bu sistem, post-stroke hastalarının EEG verilerini 5 temel kelimeye verdiği tepkilere göre sınıflandırır:

- **Sınıf 0 (Kelime 1)**: İlk temel kelime
- **Sınıf 1 (Kelime 2)**: İkinci temel kelime
- **Sınıf 2 (Kelime 3)**: Üçüncü temel kelime
- **Sınıf 3 (Kelime 4)**: Dördüncü temel kelime
- **Sınıf 4 (Kelime 5)**: Beşinci temel kelime

*Not: Gerçek kelime isimleri dataset dokümantasyonunda bulunabilir.*

---

## 📞 Destek ve Geliştirme

### Hızlı Komutlar

```bash
# Tam workflow
python3 analyze_data.py          # 1. Veri analizi
python3 model_train.py           # 2. Model eğitimi
python3 predict.py               # 3. Tahmin yapma

# Model yeniden eğitimi
rm eeg_model_*.pkl               # Eski modeli sil
python3 model_train.py           # Yeniden eğit
```

### Performans Profilleme

```bash
# Detaylı zaman analizi
time python3 model_train.py

# Bellek kullanımı izleme
/usr/bin/time -l python3 model_train.py
```

---

## ✅ Başarı Kriterleri

Sisteminiz doğru çalışıyorsa:

✓ Model eğitimi 10 dakikadan kısa sürede tamamlanır  
✓ Test doğruluğu %75'in üzerindedir  
✓ Tahmin scripti saniyeler içinde sonuç verir  
✓ RAM kullanımı 6GB'ı geçmez  
✓ Sistem donmaz veya crash olmaz  

---

## 🚀 Sonraki Adımlar

Sistemi başarıyla kurduktan sonra:

1. **Daha Fazla Veri**: Tüm dataset'i kullanarak eğitim yapın
2. **Hiperparametre Tuning**: GridSearch ile optimal parametreleri bulun
3. **Deep Learning**: Daha karmaşık modeller deneyin (PyTorch/TensorFlow)
4. **Deployment**: Web arayüzü ekleyin (Flask/Streamlit)
5. **Real-time Processing**: Canlı EEG verisi işleme

---

**Son Güncelleme**: 18 Kasım 2025  
**Platform**: macOS (M2 Air 8GB RAM)  
**Python Versiyonu**: 3.8+
