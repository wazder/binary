# 🔬 EEG Sınıflandırma Sistemi

Post-stroke hasta EEG verilerini 5 farklı duruma sınıflandıran optimize edilmiş makine öğrenmesi sistemi.

## 📊 Performans

| Metrik | Accuracy |
|--------|----------|
| **Test Accuracy** | **98.91%** |
| **Balanced Accuracy** | **99.18%** |
| **Sınıf 0** | 99.64% |
| **Sınıf 1** | 99.15% |
| **Sınıf 2** | 100.00% |
| **Sınıf 3** | 99.20% |
| **Sınıf 4** | 97.90% |

## 🚀 Hızlı Başlangıç

```bash
# 1. Sanal ortamı aktif et
source venv/bin/activate

# 2. Model eğit (4.3 saniye)
python3 scripts/model_train_improved.py

# 3. Tahmin yap
python3 scripts/predict_improved.py
```

## 📁 Klasör Yapısı

```
binary/
├── scripts/                          # Python scriptleri
│   ├── model_train_improved.py      # Gelişmiş model eğitimi (SMOTE + CV)
│   ├── predict_improved.py          # Gelişmiş tahmin sistemi
│   ├── compare_models.py            # Eski vs Yeni karşılaştırma
│   └── analyze_data.py              # Dataset analiz aracı
│
├── models/                           # Eğitilmiş modeller
│   ├── eeg_model_improved.pkl       # YENİ: %98.91 accuracy ✓
│   └── eeg_model_random_forest.pkl  # ESKİ: %87.13 accuracy
│
├── docs/                             # Dokümantasyon
│   ├── DETAYLI_ANALIZ.md           # Sorun analizi + çözümler
│   ├── README_IMPROVED.md          # Hızlı başlangıç kılavuzu
│   ├── EKSIK_RAPOR.md             # Baştan sona süreç
│   └── ROADMAP.md                  # Orijinal roadmap
│
├── old_system/                       # Eski sistem (backup)
│   ├── model_train.py
│   ├── predict.py
│   ├── analyze_data.py
│   └── test_setup.py
│
├── venv/                             # Python sanal ortamı
├── 5 Essential Words For Post-Stroke Patient EEG Dataset.csv
└── README.md                         # Bu dosya
```

## 🎯 Kullanım

### 0. Dataset Analizi (Opsiyonel)
```bash
python3 scripts/analyze_data.py
```

Dataset yapısını, sınıf dağılımını ve özellikleri gösterir.

### 1. Model Eğitimi
```bash
python3 scripts/model_train_improved.py
```

**Çıktı:**
- 5-Fold Cross-Validation: 95.44% ± 0.61%
- Test Accuracy: 98.91%
- Confusion Matrix
- Feature Importance
- Model: `models/eeg_model_improved.pkl`

### 2. Tahmin
```bash
python3 scripts/predict_improved.py
```

**Seçenekler:**
1. Tüm dataset (7000 kayıt)
2. İlk N kayıt (hızlı test)
3. İnteraktif mod (manuel EEG)

### 3. Karşılaştırma
```bash
python3 scripts/compare_models.py
```

Eski ve yeni modeli yan yana karşılaştırır.

## 🔧 Optimizasyonlar

1. **SMOTE**: Class imbalance çözümü
2. **Feature Engineering**: 512 → 523 feature
3. **Hyperparameters**: 200 ağaç, depth=20
4. **Cross-Validation**: 5-fold stratified CV

## 📖 Detaylı Dokümantasyon

- **`docs/DETAYLI_ANALIZ.md`**: Sorun tespiti ve çözümler (15KB)
- **`docs/README_IMPROVED.md`**: Hızlı başlangıç
- **`docs/EKSIK_RAPOR.md`**: Baştan sona süreç

## 💻 Sistem Gereksinimleri

- CPU: M2 Air (8 core) ✓
- RAM: 1-2GB (8GB yeterli) ✓
- Eğitim: 4.3 saniye
- Tahmin: 7000 kayıt < 5 saniye

## ✅ Sonuç

✅ Test Accuracy: **98.91%**  
✅ Tüm sınıflarda **%97+**  
✅ M2 Air'de sorunsuz çalışıyor  
✅ Kullanıma hazır!  
