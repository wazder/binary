#!/usr/bin/env python3
"""
IMPROVED EEG PREDICTION SYSTEM
- Uses model trained with SMOTE
- Feature engineering with 523 features
- Higher accuracy
"""

import pandas as pd
import numpy as np
import pickle
import sys

def extract_features(eeg_signal):
    """Extract features from single EEG signal"""
    features = []
    
    # 1. Original values
    features.extend(eeg_signal)
    
    # 2. Statistical features
    features.append(np.mean(eeg_signal))
    features.append(np.std(eeg_signal))
    features.append(np.median(eeg_signal))
    features.append(np.min(eeg_signal))
    features.append(np.max(eeg_signal))
    features.append(np.percentile(eeg_signal, 25))
    features.append(np.percentile(eeg_signal, 75))
    
    # 3. Signal changes
    diff = np.diff(eeg_signal)
    features.append(np.mean(diff))
    features.append(np.std(diff))
    features.append(np.max(np.abs(diff)))
    
    # 4. Zero crossings
    zero_crossings = np.sum(np.diff(np.sign(eeg_signal - np.mean(eeg_signal))) != 0)
    features.append(zero_crossings)
    
    return np.array(features)

def load_model(model_file='models/eeg_model_improved.pkl'):
    """Load trained model"""
    print(f"Loading model: {model_file}")
    
    with open(model_file, 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    scaler = model_data['scaler']
    label_to_class = model_data['label_to_class']
    class_to_label = model_data['class_to_label']
    
    print(f"Model loaded (version: {model_data.get('version', 'unknown')})")
    print(f"   Number of classes: {len(label_to_class)}")
    
    return model, scaler, label_to_class, class_to_label

def parse_eeg_data(eeg_string):
    """Parse EEG string"""
    eeg_data = str(eeg_string).strip('"').strip()
    
    if eeg_data.startswith('['):
        eeg_data = eeg_data[1:]
    if eeg_data.endswith(']'):
        eeg_data = eeg_data[:-1]
    
    eeg_values = [int(x) for x in eeg_data.split() if x.strip()]
    
    return eeg_values

def predict_single(model, scaler, eeg_data, class_to_label):
    """Make prediction for single EEG record"""
    
    if len(eeg_data) != 512:
        raise ValueError(f"EEG data must contain 512 values (current: {len(eeg_data)})")
    
    # Feature extraction
    features = extract_features(np.array(eeg_data))
    features = features.reshape(1, -1)
    
    # Normalize
    features_scaled = scaler.transform(features)
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    return prediction, probabilities

def print_progress_bar(current, total, correct, bar_length=50):
    """Display ASCII art progress bar"""
    percent = current / total
    filled = int(bar_length * percent)
    bar = '█' * filled + '░' * (bar_length - filled)
    accuracy = (correct / current * 100) if current > 0 else 0
    
    print(f"\r   [{bar}] {current}/{total} ({percent*100:.1f}%) | Acc: {accuracy:.2f}%  ", end='', flush=True)

def predict_batch(model, scaler, label_to_class, class_to_label, csv_file, limit=None, save_results=True):
    """Make predictions for all records in CSV"""
    
    print(f"\nLoading data: {csv_file}")
    
    df = pd.read_csv(csv_file, header=None)
    df.columns = ['eeg_data', 'label_str', 'label_array']
    
    if limit:
        df = df.head(limit)
    
    print(f"{len(df)} records loaded")
    
    results = []
    correct = 0
    total = 0
    
    print("\nMaking predictions...\n")
    
    for idx, row in df.iterrows():
        try:
            # Parse EEG
            eeg_values = parse_eeg_data(row['eeg_data'])
            
            if len(eeg_values) != 512:
                continue
            
            # Actual label
            actual_label = label_to_class[row['label_str']]
            
            # Predict
            predicted_label, probabilities = predict_single(
                model, scaler, eeg_values, class_to_label
            )
            
            # Result
            is_correct = (predicted_label == actual_label)
            if is_correct:
                correct += 1
            total += 1
            
            # Add EEG statistics
            eeg_arr = np.array(eeg_values)
            
            results.append({
                'index': idx,
                'actual': actual_label,
                'predicted': predicted_label,
                'correct': is_correct,
                'confidence': probabilities[predicted_label] * 100,
                'probabilities': probabilities.tolist(),
                'label_str': row['label_str'],
                'eeg_values': eeg_values,
                'eeg_stats': {
                    'mean': float(eeg_arr.mean()),
                    'std': float(eeg_arr.std()),
                    'min': int(eeg_arr.min()),
                    'max': int(eeg_arr.max()),
                    'median': float(np.median(eeg_arr))
                }
            })
            
            # Update progress bar (every 50 records or last record)
            if total % 50 == 0 or total == len(df):
                print_progress_bar(total, len(df), correct)
        
        except Exception as e:
            continue
    
    # Complete progress bar and move to new line
    print_progress_bar(total, len(df), correct)
    print()
    
    # Results
    accuracy = (correct / total * 100) if total > 0 else 0
    
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    print(f"Total test: {total}")
    print(f"Correct: {correct}")
    print(f"Wrong: {total - correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    
    # Class-wise accuracy
    print("\nClass-wise performance:")
    for class_id in sorted(set([r['actual'] for r in results])):
        class_results = [r for r in results if r['actual'] == class_id]
        class_correct = sum(1 for r in class_results if r['correct'])
        class_total = len(class_results)
        class_acc = (class_correct / class_total * 100) if class_total > 0 else 0
        print(f"   Class {class_id}: {class_acc:5.1f}% ({class_correct}/{class_total})")
    
    # Average confidence
    avg_confidence = np.mean([r['confidence'] for r in results])
    print(f"\nAverage confidence: {avg_confidence:.2f}%")
    
    # Save predictions
    if save_results:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        predictions_file = f'data/predictions_{timestamp}.pkl'
        
        with open(predictions_file, 'wb') as f:
            pickle.dump({
                'results': results,
                'summary': {
                    'total': total,
                    'correct': correct,
                    'accuracy': accuracy,
                    'timestamp': timestamp
                }
            }, f)
        
        print(f"\nPredictions saved: {predictions_file}")
        print(f"   For Excel report: python3 scripts/export_to_excel.py {predictions_file}")
    
    return results

def interactive_mode(model, scaler, class_to_label):
    """Interactive mode: Get EEG data from user"""
    
    print("\n" + "="*80)
    print("INTERACTIVE MODE")
    print("="*80)
    print("Enter 512 EEG values separated by spaces (or 'q' to quit)")
    print()
    
    while True:
        try:
            user_input = input("EEG data: ").strip()
            
            if user_input.lower() == 'q':
                print("Exiting...")
                break
            
            # Parse
            eeg_values = [int(x) for x in user_input.split() if x.strip()]
            
            if len(eeg_values) != 512:
                print(f"Error: {len(eeg_values)} values found, must be 512!")
                continue
            
            # Predict
            prediction, probabilities = predict_single(
                model, scaler, eeg_values, class_to_label
            )
            
            # Result
            print(f"\nPrediction: Class {prediction}")
            print(f"   Confidence: {probabilities[prediction]*100:.2f}%")
            print(f"\n   All probabilities:")
            for i, prob in enumerate(probabilities):
                bar = "█" * int(prob * 50)
                print(f"      Class {i}: {prob*100:5.2f}% {bar}")
            print()
        
        except ValueError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Unexpected error: {e}")

def main():
    """Main function"""
    
    print("="*80)
    print("IMPROVED EEG PREDICTION SYSTEM")
    print("="*80)
    
    # Load model
    try:
        model, scaler, label_to_class, class_to_label = load_model('models/eeg_model_improved.pkl')
    except FileNotFoundError:
        print("Error: models/eeg_model_improved.pkl not found!")
        print("   Please run 'python3 scripts/model_train_improved.py' first.")
        sys.exit(1)
    
    # Menu
    print("\nWhat would you like to do?")
    print("   1. Test full dataset")
    print("   2. Test first N records")
    print("   3. Interactive mode (manual EEG input)")
    print()
    
    choice = input("Your choice (1-3): ").strip()
    
    if choice == '1':
        # Full dataset
        results = predict_batch(
            model, scaler, label_to_class, class_to_label,
            'data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv'
        )
    
    elif choice == '2':
        # First N records
        n = int(input("How many records to test? "))
        results = predict_batch(
            model, scaler, label_to_class, class_to_label,
            'data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv',
            limit=n
        )
    
    elif choice == '3':
        # Interactive
        interactive_mode(model, scaler, class_to_label)
    
    else:
        print("Invalid choice!")
        sys.exit(1)

if __name__ == '__main__':
    main()
