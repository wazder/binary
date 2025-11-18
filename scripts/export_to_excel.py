#!/usr/bin/env python3
"""
EXCEL RAPOR OLUŞTURUCU
Model tahminlerini ve ground truth'u Excel tablosuna aktarır
"""

import pandas as pd
import numpy as np
import pickle
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
import sys
from datetime import datetime

def extract_features(eeg_signal):
    """EEG sinyalinden feature çıkar"""
    features = []
    features.extend(eeg_signal)
    features.append(np.mean(eeg_signal))
    features.append(np.std(eeg_signal))
    features.append(np.median(eeg_signal))
    features.append(np.min(eeg_signal))
    features.append(np.max(eeg_signal))
    features.append(np.percentile(eeg_signal, 25))
    features.append(np.percentile(eeg_signal, 75))
    diff = np.diff(eeg_signal)
    features.append(np.mean(diff))
    features.append(np.std(diff))
    features.append(np.max(np.abs(diff)))
    zero_crossings = np.sum(np.diff(np.sign(eeg_signal - np.mean(eeg_signal))) != 0)
    features.append(zero_crossings)
    return np.array(features)

def load_model():
    """Model yükle"""
    print("📂 Model yükleniyor...")
    with open('models/eeg_model_improved.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    print(f"✓ Model yüklendi")
    return (model_data['model'], model_data['scaler'], 
            model_data['label_to_class'], model_data['class_to_label'])

def parse_eeg_data(eeg_string):
    """EEG string parse et"""
    eeg_data = str(eeg_string).strip('"').strip()
    if eeg_data.startswith('['):
        eeg_data = eeg_data[1:]
    if eeg_data.endswith(']'):
        eeg_data = eeg_data[:-1]
    eeg_values = [int(x) for x in eeg_data.split() if x.strip()]
    return eeg_values

def create_excel_report(limit=None):
    """Excel raporu oluştur"""
    
    print("="*80)
    print("EXCEL RAPOR OLUŞTURUCU")
    print("="*80)
    
    # Model yükle
    model, scaler, label_to_class, class_to_label = load_model()
    
    # Dataset yükle
    print("\n📂 Dataset yükleniyor...")
    df = pd.read_csv('data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv', header=None)
    df.columns = ['eeg_data', 'label_str', 'label_array']
    
    if limit:
        df = df.head(limit)
        print(f"✓ İlk {len(df)} kayıt yüklendi")
    else:
        print(f"✓ {len(df)} kayıt yüklendi")
    
    # Tahminleri yap
    print("\n🔄 Tahminler yapılıyor...")
    results = []
    
    for idx, row in df.iterrows():
        try:
            # EEG parse
            eeg_values = parse_eeg_data(row['eeg_data'])
            
            if len(eeg_values) != 512:
                continue
            
            # Ground truth
            ground_truth = label_to_class[row['label_str']]
            
            # Feature extraction
            features = extract_features(np.array(eeg_values))
            features_scaled = scaler.transform(features.reshape(1, -1))
            
            # Tahmin
            prediction = model.predict(features_scaled)[0]
            probabilities = model.predict_proba(features_scaled)[0]
            confidence = probabilities[prediction] * 100
            
            # Sonuç
            is_correct = (prediction == ground_truth)
            
            # EEG istatistikleri
            eeg_arr = np.array(eeg_values)
            
            # En benzer sınıfı bul (en yüksek ikinci olasılık)
            probs_sorted = sorted(enumerate(probabilities), key=lambda x: x[1], reverse=True)
            second_best_class = probs_sorted[1][0]
            second_best_prob = probs_sorted[1][1] * 100
            
            # Sonuç dictionary'si oluştur
            result_dict = {
                'Kayıt No': idx,
                'Ground Truth': ground_truth,
                'Tahmin': prediction,
                'Doğru/Yanlış': '✓ DOĞRU' if is_correct else '✗ YANLIŞ',
                'Güven (%)': round(confidence, 2),
                'En Benzer Sınıf': second_best_class,
                'Benzerlik (%)': round(second_best_prob, 2),
                'Sınıf 0 (%)': round(probabilities[0] * 100, 2),
                'Sınıf 1 (%)': round(probabilities[1] * 100, 2),
                'Sınıf 2 (%)': round(probabilities[2] * 100, 2),
                'Sınıf 3 (%)': round(probabilities[3] * 100, 2),
                'Sınıf 4 (%)': round(probabilities[4] * 100, 2),
                'EEG Mean': round(eeg_arr.mean(), 2),
                'EEG Std': round(eeg_arr.std(), 2),
                'EEG Min': int(eeg_arr.min()),
                'EEG Max': int(eeg_arr.max()),
                'EEG Median': round(np.median(eeg_arr), 2),
                'Label String': row['label_str']
            }
            
            # 512 EEG değerini ekle
            for i, val in enumerate(eeg_values):
                result_dict[f'EEG_{i+1}'] = val
            
            results.append(result_dict)
            
            if (idx + 1) % 1000 == 0:
                print(f"   {idx + 1} kayıt işlendi...")
        
        except Exception as e:
            continue
    
    # DataFrame oluştur
    results_df = pd.DataFrame(results)
    
    print(f"\n✓ {len(results_df)} kayıt işlendi")
    
    # Excel oluştur
    print("\n📊 Excel dosyası oluşturuluyor...")
    
    wb = Workbook()
    
    # Sheet 1: Detaylı Sonuçlar
    ws1 = wb.active
    ws1.title = "Detaylı Sonuçlar"
    
    # Başlık stili
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    
    # Data ekle
    for r_idx, row in enumerate(dataframe_to_rows(results_df, index=False, header=True), 1):
        for c_idx, value in enumerate(row, 1):
            cell = ws1.cell(row=r_idx, column=c_idx, value=value)
            
            # Başlık formatı
            if r_idx == 1:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal='center', vertical='center')
            else:
                # Doğru/Yanlış renklendirme
                if c_idx == 4:  # Doğru/Yanlış sütunu
                    if value == '✓ DOĞRU':
                        cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                        cell.font = Font(color="006100", bold=True)
                    else:
                        cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                        cell.font = Font(color="9C0006", bold=True)
                
                # Ground Truth vs Tahmin karşılaştırması
                if c_idx in [2, 3]:  # Ground Truth ve Tahmin
                    if ws1.cell(row=r_idx, column=2).value == ws1.cell(row=r_idx, column=3).value:
                        cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
                
                # En Benzer Sınıf renklendirme (turuncu/sarı)
                if c_idx == 6:  # En Benzer Sınıf sütunu
                    cell.fill = PatternFill(start_color="FFE699", end_color="FFE699", fill_type="solid")
                    cell.font = Font(color="7F6000", bold=True)
    
    # Sütun genişlikleri
    ws1.column_dimensions['A'].width = 12
    ws1.column_dimensions['B'].width = 15
    ws1.column_dimensions['C'].width = 12
    ws1.column_dimensions['D'].width = 15
    ws1.column_dimensions['E'].width = 12
    ws1.column_dimensions['F'].width = 12
    ws1.column_dimensions['G'].width = 12
    ws1.column_dimensions['H'].width = 12
    ws1.column_dimensions['I'].width = 12
    ws1.column_dimensions['J'].width = 12
    ws1.column_dimensions['K'].width = 12
    ws1.column_dimensions['L'].width = 12
    ws1.column_dimensions['M'].width = 12
    ws1.column_dimensions['N'].width = 12
    ws1.column_dimensions['O'].width = 12
    ws1.column_dimensions['P'].width = 30
    
    # Sheet 2: Özet İstatistikler
    ws2 = wb.create_sheet("Özet İstatistikler")
    
    # Başlık
    ws2.cell(row=1, column=1, value='PERFORMANS ÖZETİ')
    ws2.cell(row=1, column=1).font = Font(bold=True, size=14)
    
    # Genel istatistikler
    total = len(results_df)
    correct = len(results_df[results_df['Doğru/Yanlış'] == '✓ DOĞRU'])
    incorrect = total - correct
    accuracy = (correct / total * 100) if total > 0 else 0
    
    stats = [
        ['', ''],
        ['Toplam Kayıt', total],
        ['Doğru Tahmin', correct],
        ['Yanlış Tahmin', incorrect],
        ['Accuracy (%)', round(accuracy, 2)],
        ['', ''],
        ['SINIF BAZINDA PERFORMANS', ''],
    ]
    
    # Sınıf bazında
    for class_id in sorted(results_df['Ground Truth'].unique()):
        class_data = results_df[results_df['Ground Truth'] == class_id]
        class_correct = len(class_data[class_data['Doğru/Yanlış'] == '✓ DOĞRU'])
        class_total = len(class_data)
        class_acc = (class_correct / class_total * 100) if class_total > 0 else 0
        
        stats.append([f'Sınıf {class_id}', f'{class_acc:.2f}% ({class_correct}/{class_total})'])
    
    # İstatistikleri yaz
    for r_idx, (key, value) in enumerate(stats, 1):
        cell_a = ws2.cell(row=r_idx, column=1, value=key)
        cell_b = ws2.cell(row=r_idx, column=2, value=value)
        
        if key in ['', 'SINIF BAZINDA PERFORMANS']:
            cell_a.font = Font(bold=True)
        
        if key == 'Accuracy (%)':
            cell_b.fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
            cell_b.font = Font(bold=True, size=12)
    
    ws2.column_dimensions['A'].width = 30
    ws2.column_dimensions['B'].width = 25
    
    # Sheet 3: Confusion Matrix
    ws3 = wb.create_sheet("Confusion Matrix")
    
    # Confusion matrix hesapla
    all_classes = list(range(5))  # 0, 1, 2, 3, 4
    cm = np.zeros((5, 5), dtype=int)
    
    for _, row in results_df.iterrows():
        gt = row['Ground Truth']
        pred = row['Tahmin']
        cm[gt][pred] += 1
    
    # Başlık
    ws3.cell(row=1, column=1, value='Confusion Matrix')
    ws3.cell(row=1, column=1).font = Font(bold=True, size=14)
    
    # Sütun başlıkları
    ws3.cell(row=3, column=1, value='')
    ws3.cell(row=3, column=2, value='Tahmin →')
    ws3.cell(row=3, column=2).font = Font(bold=True)
    
    for i, class_id in enumerate(all_classes):
        cell = ws3.cell(row=4, column=i+2, value=f'Sınıf {class_id}')
        cell.fill = header_fill
        cell.font = header_font
    
    # Satır başlıkları ve değerler
    for i, gt_class in enumerate(all_classes):
        if i == 0:
            ws3.cell(row=i+5, column=1, value='Gerçek ↓').font = Font(bold=True)
        
        cell = ws3.cell(row=i+5, column=1, value=f'Sınıf {gt_class}')
        cell.fill = PatternFill(start_color="E7E6E6", end_color="E7E6E6", fill_type="solid")
        cell.font = Font(bold=True)
        
        for j, pred_class in enumerate(all_classes):
            value = int(cm[i][j])
            cell = ws3.cell(row=i+5, column=j+2, value=value)
            
            # Diagonal (doğru tahminler) yeşil
            if i == j:
                cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                cell.font = Font(bold=True, color="006100")
            # Yanlış tahminler kırmızı (eğer 0'dan büyükse)
            elif value > 0:
                cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                cell.font = Font(color="9C0006")
            
            cell.alignment = Alignment(horizontal='center')
    
    ws3.column_dimensions['A'].width = 15
    for col in ['B', 'C', 'D', 'E', 'F']:
        ws3.column_dimensions[col].width = 12
    
    # Sheet 4: Yanlış Tahminler
    ws4 = wb.create_sheet("Yanlış Tahminler")
    
    wrong_predictions = results_df[results_df['Doğru/Yanlış'] == '✗ YANLIŞ'].copy()
    
    ws4.cell(row=1, column=1, value=f'YANLIŞ TAHMİNLER (Toplam: {len(wrong_predictions)})')
    ws4.cell(row=1, column=1).font = Font(bold=True, size=14, color="9C0006")
    
    if len(wrong_predictions) > 0:
        for r_idx, row in enumerate(dataframe_to_rows(wrong_predictions, index=False, header=True), 3):
            for c_idx, value in enumerate(row, 1):
                cell = ws4.cell(row=r_idx, column=c_idx, value=value)
                
                if r_idx == 3:
                    cell.fill = PatternFill(start_color="9C0006", end_color="9C0006", fill_type="solid")
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.alignment = Alignment(horizontal='center')
    else:
        ws4.cell(row=3, column=1, value='Tebrikler! Hiç yanlış tahmin yok! 🎉')
        ws4.cell(row=3, column=1).font = Font(bold=True, size=12, color="006100")
    
    # Dosyayı tarih-saat ile kaydet
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'data/EEG_Tahmin_Raporu_{timestamp}.xlsx'
    wb.save(filename)
    
    print(f"✓ Excel dosyası oluşturuldu: {filename}")
    
    # Özet göster
    print("\n" + "="*80)
    print("ÖZET")
    print("="*80)
    print(f"Toplam kayıt: {total}")
    print(f"Doğru: {correct} ({accuracy:.2f}%)")
    print(f"Yanlış: {incorrect}")
    print(f"\nExcel dosyası: {filename}")
    print("\n📊 Sheet'ler:")
    print("   1. Detaylı Sonuçlar    - Tüm tahminler ve karşılaştırmalar")
    print("   2. Özet İstatistikler  - Performans metrikleri")
    print("   3. Confusion Matrix    - Sınıf bazında karışıklık matrisi")
    print("   4. Yanlış Tahminler    - Sadece hatalı tahminler")

def main():
    """Ana fonksiyon"""
    
    print("\n📋 Kaç kayıt işlensin?")
    print("   1. İlk 100 kayıt (hızlı test)")
    print("   2. İlk 1000 kayıt")
    print("   3. Tüm dataset (7000 kayıt)")
    print()
    
    choice = input("Seçiminiz (1-3): ").strip()
    
    if choice == '1':
        create_excel_report(limit=100)
    elif choice == '2':
        create_excel_report(limit=1000)
    elif choice == '3':
        create_excel_report()
    else:
        print("❌ Geçersiz seçim!")
        sys.exit(1)

if __name__ == '__main__':
    main()
