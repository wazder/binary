#!/usr/bin/env python3
"""
EXCEL REPORT GENERATOR
Converts saved prediction results to Excel spreadsheet
"""

import pandas as pd
import numpy as np
import pickle
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
import sys
import os
from datetime import datetime
import glob

def load_predictions(predictions_file=None):
    """Load saved predictions"""
    
    if predictions_file:
        # Use specified file
        if not os.path.exists(predictions_file):
            print(f"File not found: {predictions_file}")
            sys.exit(1)
        pred_file = predictions_file
    else:
        # Find most recent predictions file
        pred_files = glob.glob('data/predictions_*.pkl')
        if not pred_files:
            print("No prediction files found in data/ folder")
            print("   Please run: python3 scripts/predict_improved.py")
            sys.exit(1)
        
        pred_file = max(pred_files, key=os.path.getctime)
        print(f"Using most recent predictions: {pred_file}")
    
    print(f"Loading predictions from: {pred_file}")
    
    with open(pred_file, 'rb') as f:
        data = pickle.load(f)
    
    results = data['results']
    summary = data['summary']
    
    print(f"Loaded {len(results)} predictions")
    print(f"   Accuracy: {summary['accuracy']:.2f}%")
    print(f"   Timestamp: {summary['timestamp']}")
    
    return results, summary

def create_excel_report(predictions_file=None):
    """Create Excel report from saved predictions"""
    
    print("="*80)
    print("EXCEL REPORT GENERATOR")
    print("="*80)
    
    # Load predictions
    results, summary = load_predictions(predictions_file)
    
    # Convert to DataFrame format for Excel
    print("\nConverting to Excel format...")
    excel_data = []
    
    for r in results:
        probabilities = r['probabilities']
        eeg_values = r['eeg_values']
        eeg_stats = r['eeg_stats']
        
        # Find second best class
        probs_with_idx = sorted(enumerate(probabilities), key=lambda x: x[1], reverse=True)
        second_best_class = probs_with_idx[1][0]
        second_best_prob = probs_with_idx[1][1] * 100
        
        row_dict = {
            'Record No': r['index'],
            'Ground Truth': r['actual'],
            'Prediction': r['predicted'],
            'Correct/Wrong': '✓ CORRECT' if r['correct'] else '✗ WRONG',
            'Confidence (%)': round(r['confidence'], 2),
            'Most Similar Class': second_best_class,
            'Similarity (%)': round(second_best_prob, 2),
            'Class 0 (%)': round(probabilities[0] * 100, 2),
            'Class 1 (%)': round(probabilities[1] * 100, 2),
            'Class 2 (%)': round(probabilities[2] * 100, 2),
            'Class 3 (%)': round(probabilities[3] * 100, 2),
            'Class 4 (%)': round(probabilities[4] * 100, 2),
            'EEG Mean': round(eeg_stats['mean'], 2),
            'EEG Std': round(eeg_stats['std'], 2),
            'EEG Min': eeg_stats['min'],
            'EEG Max': eeg_stats['max'],
            'EEG Median': round(eeg_stats['median'], 2),
            'Label String': r['label_str']
        }
        
        # Add 512 EEG values
        for i, val in enumerate(eeg_values):
            row_dict[f'EEG_{i+1}'] = val
        
        excel_data.append(row_dict)
    
    # Create DataFrame
    results_df = pd.DataFrame(excel_data)
    
    print(f"{len(results_df)} records converted")
    
    # Create Excel
    print("\nCreating Excel file...")
    
    wb = Workbook()
    
    # Sheet 1: Detailed Results
    ws1 = wb.active
    ws1.title = "Detailed Results"
    
    # Header style
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    
    # Add data
    for r_idx, row in enumerate(dataframe_to_rows(results_df, index=False, header=True), 1):
        for c_idx, value in enumerate(row, 1):
            cell = ws1.cell(row=r_idx, column=c_idx, value=value)
            
            # Header format
            if r_idx == 1:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal='center', vertical='center')
            else:
                # Correct/Wrong coloring
                if c_idx == 4:  # Correct/Wrong column
                    if value == '✓ CORRECT':
                        cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                        cell.font = Font(color="006100", bold=True)
                    else:
                        cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                        cell.font = Font(color="9C0006", bold=True)
                
                # Ground Truth vs Prediction comparison
                if c_idx in [2, 3]:  # Ground Truth and Prediction
                    if ws1.cell(row=r_idx, column=2).value == ws1.cell(row=r_idx, column=3).value:
                        cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
                
                # Most Similar Class coloring (orange/yellow)
                if c_idx == 6:  # Most Similar Class column
                    cell.fill = PatternFill(start_color="FFE699", end_color="FFE699", fill_type="solid")
                    cell.font = Font(color="7F6000", bold=True)
    
    # Column widths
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
    
    # Sheet 2: Summary Statistics
    ws2 = wb.create_sheet("Summary Statistics")
    
    # Title
    ws2.cell(row=1, column=1, value='PERFORMANCE SUMMARY')
    ws2.cell(row=1, column=1).font = Font(bold=True, size=14)
    
    # General statistics
    total = len(results_df)
    correct = len(results_df[results_df['Correct/Wrong'] == '✓ CORRECT'])
    incorrect = total - correct
    accuracy = (correct / total * 100) if total > 0 else 0
    
    stats = [
        ['', ''],
        ['Total Records', total],
        ['Correct Predictions', correct],
        ['Wrong Predictions', incorrect],
        ['Accuracy (%)', round(accuracy, 2)],
        ['', ''],
        ['CLASS-WISE PERFORMANCE', ''],
    ]
    
    # Class-wise
    for class_id in sorted(results_df['Ground Truth'].unique()):
        class_data = results_df[results_df['Ground Truth'] == class_id]
        class_correct = len(class_data[class_data['Correct/Wrong'] == '✓ CORRECT'])
        class_total = len(class_data)
        class_acc = (class_correct / class_total * 100) if class_total > 0 else 0
        
        stats.append([f'Class {class_id}', f'{class_acc:.2f}% ({class_correct}/{class_total})'])
    
    # Write statistics
    for r_idx, (key, value) in enumerate(stats, 1):
        cell_a = ws2.cell(row=r_idx, column=1, value=key)
        cell_b = ws2.cell(row=r_idx, column=2, value=value)
        
        if key in ['', 'CLASS-WISE PERFORMANCE']:
            cell_a.font = Font(bold=True)
        
        if key == 'Accuracy (%)':
            cell_b.fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
            cell_b.font = Font(bold=True, size=12)
    
    ws2.column_dimensions['A'].width = 30
    ws2.column_dimensions['B'].width = 25
    
    # Sheet 3: Confusion Matrix
    ws3 = wb.create_sheet("Confusion Matrix")
    
    # Calculate confusion matrix
    all_classes = list(range(5))  # 0, 1, 2, 3, 4
    cm = np.zeros((5, 5), dtype=int)
    
    for _, row in results_df.iterrows():
        gt = row['Ground Truth']
        pred = row['Prediction']
        cm[gt][pred] += 1
    
    # Title
    ws3.cell(row=1, column=1, value='Confusion Matrix')
    ws3.cell(row=1, column=1).font = Font(bold=True, size=14)
    
    # Column headers
    ws3.cell(row=3, column=1, value='')
    ws3.cell(row=3, column=2, value='Predicted →')
    ws3.cell(row=3, column=2).font = Font(bold=True)
    
    for i, class_id in enumerate(all_classes):
        cell = ws3.cell(row=4, column=i+2, value=f'Class {class_id}')
        cell.fill = header_fill
        cell.font = header_font
    
    # Row headers and values
    for i, gt_class in enumerate(all_classes):
        if i == 0:
            ws3.cell(row=i+5, column=1, value='Actual ↓').font = Font(bold=True)
        
        cell = ws3.cell(row=i+5, column=1, value=f'Class {gt_class}')
        cell.fill = PatternFill(start_color="E7E6E6", end_color="E7E6E6", fill_type="solid")
        cell.font = Font(bold=True)
        
        for j, pred_class in enumerate(all_classes):
            value = int(cm[i][j])
            cell = ws3.cell(row=i+5, column=j+2, value=value)
            
            # Diagonal (correct predictions) green
            if i == j:
                cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                cell.font = Font(bold=True, color="006100")
            # Wrong predictions red (if greater than 0)
            elif value > 0:
                cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                cell.font = Font(color="9C0006")
            
            cell.alignment = Alignment(horizontal='center')
    
    ws3.column_dimensions['A'].width = 15
    for col in ['B', 'C', 'D', 'E', 'F']:
        ws3.column_dimensions[col].width = 12
    
    # Sheet 4: Wrong Predictions
    ws4 = wb.create_sheet("Wrong Predictions")
    
    wrong_predictions = results_df[results_df['Correct/Wrong'] == '✗ WRONG'].copy()
    
    ws4.cell(row=1, column=1, value=f'WRONG PREDICTIONS (Total: {len(wrong_predictions)})')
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
        ws4.cell(row=3, column=1, value='Congratulations! No wrong predictions! 🎉')
        ws4.cell(row=3, column=1).font = Font(bold=True, size=12, color="006100")
    
    # Save file with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'data/EEG_Prediction_Report_{timestamp}.xlsx'
    wb.save(filename)
    
    print(f"Excel file created: {filename}")
    
    # Show summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total records: {total}")
    print(f"Correct: {correct} ({accuracy:.2f}%)")
    print(f"Wrong: {incorrect}")
    print(f"\nExcel file: {filename}")
    print("\nSheets:")
    print("   1. Detailed Results    - All predictions and comparisons")
    print("   2. Summary Statistics  - Performance metrics")
    print("   3. Confusion Matrix    - Class-wise confusion matrix")
    print("   4. Wrong Predictions   - Only incorrect predictions")

def main():
    """Main function"""
    
    print("\nExcel Report Options:")
    print("   1. Use most recent predictions")
    print("   2. Specify predictions file")
    print()
    
    choice = input("Your choice (1-2): ").strip()
    
    if choice == '1':
        create_excel_report()
    elif choice == '2':
        pred_file = input("Predictions file path: ").strip()
        create_excel_report(predictions_file=pred_file)
    else:
        print("Invalid choice!")
        sys.exit(1)

if __name__ == '__main__':
    # Check if predictions file specified as argument
    if len(sys.argv) > 1:
        create_excel_report(predictions_file=sys.argv[1])
    else:
        main()
