#!/usr/bin/env python3
"""
Hızlı Test Scripti
Sisteminizin doğru kurulduğunu ve çalıştığını test eder
"""

import sys

def check_imports():
    """Gerekli kütüphaneleri kontrol et"""
    print("🔍 Python kütüphaneleri kontrol ediliyor...\n")
    
    required = {
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn'
    }
    
    all_ok = True
    for module, name in required.items():
        try:
            __import__(module)
            print(f"   ✅ {name} - Yüklü")
        except ImportError:
            print(f"   ❌ {name} - Eksik")
            all_ok = False
    
    return all_ok

def check_dataset():
    """Dataset dosyasını kontrol et"""
    import os
    print("\n📂 Dataset kontrolü...\n")
    
    dataset_path = "5 Essential Words For Post-Stroke Patient EEG Dataset.csv"
    
    if os.path.exists(dataset_path):
        size_mb = os.path.getsize(dataset_path) / (1024 * 1024)
        print(f"   ✅ Dataset bulundu ({size_mb:.1f} MB)")
        return True
    else:
        print(f"   ❌ Dataset bulunamadı: {dataset_path}")
        return False

def check_python_version():
    """Python versiyonunu kontrol et"""
    print("🐍 Python versiyonu kontrol ediliyor...\n")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major == 3 and version.minor >= 8:
        print(f"   ✅ Python {version_str} - Uygun")
        return True
    else:
        print(f"   ⚠️  Python {version_str} - Python 3.8+ önerilir")
        return False

def main():
    print("=" * 60)
    print("  EEG Sınıflandırma Sistemi - Kurulum Testi")
    print("=" * 60)
    print()
    
    checks = []
    
    # Python versiyonu
    checks.append(check_python_version())
    
    # Kütüphaneler
    checks.append(check_imports())
    
    # Dataset
    checks.append(check_dataset())
    
    print("\n" + "=" * 60)
    
    if all(checks):
        print("✅ TÜM KONTROLLER BAŞARILI!")
        print("\n🚀 Sisteminiz kullanıma hazır!")
        print("\n📖 Kullanım için:")
        print("   1. ROADMAP.md dosyasını okuyun")
        print("   2. python3 model_train.py ile eğitime başlayın")
    else:
        print("⚠️  BAZI KONTROLLER BAŞARISIZ")
        print("\n🔧 Çözüm:")
        print("   pip3 install -r requirements.txt")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
