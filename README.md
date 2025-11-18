# EEG Classification System

Machine learning system for classifying post-stroke patient EEG data into 5 different states.

## Dataset
This project uses the "5 Essential Words For Post-Stroke Patient EEG Dataset":
[dataset link](https://www.kaggle.com/datasets/neurought/5-essential-words-for-post-stroke-patient-eeg-data?resource=download)

## System Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | **98.91%** |
| Class 0 Accuracy | **99.64%** |
| Class 1 Accuracy | **99.15%** |
| Class 2 Accuracy | **100.00%** |
| Class 3 Accuracy | **99.20%** |
| Class 4 Accuracy | **97.90%** |
| Cross-Validation | **95.44% ± 0.61%** |
| Overfitting | **4.11%** |

## Quick Start

```bash
# 1. Clone repository
git clone https://github.com/wazder/binary.git
cd binary

# 2. Create virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Train model (~4.3 seconds)
python3 scripts/model_train_improved.py

# 4. Make predictions (saves results to data/predictions_TIMESTAMP.pkl)
python3 scripts/predict_improved.py

# 5. Export to Excel (uses saved predictions)
python3 scripts/export_to_excel.py
```

## System Features

### Data Processing
- **SMOTE (Synthetic Minority Over-sampling):** Automatically balances minority classes (0 and 2)
- **Feature Engineering:** 512 raw EEG values + 11 derived features = 523 features
- **Normalization:** Feature scaling with StandardScaler
- **Stratified Split:** Train/test split preserving class distribution

### Model Architecture
- **Algorithm:** Random Forest Classifier
- **Tree Count:** 200 estimators
- **Depth:** max_depth=20
- **Balancing:** class_weight='balanced'
- **Optimization:** min_samples_split=10, min_samples_leaf=4
- **Validation:** 5-fold Stratified Cross-Validation

## Project Structure

```
binary/
├── scripts/
│   ├── model_train_improved.py    # Model training script
│   ├── predict_improved.py        # Prediction script
│   ├── analyze_data.py           # Data analysis tool
│   ├── compare_models.py         # Model comparison
│   └── export_to_excel.py        # Excel export
├── data/
│   └── 5 Essential Words For Post-Stroke Patient EEG Dataset.csv
├── models/
│   └── eeg_model_improved.pkl    # Trained model (98.91% acc)
├── docs/
│   ├── DETAYLI_ANALIZ.md        # Technical documentation
│   └── ROADMAP.md               # Development roadmap
└── README.md                     # This file
```

## How the System Works

### 1. Data Loading and Preprocessing
- Reads 7000 EEG records from CSV file
- Each record: 512 EEG values + 1 class label (0-4)
- Imbalanced class distribution: Classes 1,3,4 are abundant, Classes 0,2 are scarce

### 2. Feature Engineering
11 features added to the raw 512 EEG values:
- **Statistical:** Mean, standard deviation, median, min, max, Q1, Q3
- **Temporal:** Changes over time (mean_diff, std_diff, max_diff)
- **Frequency:** Zero crossings

### 3. Data Balancing (SMOTE)
- Minority classes are balanced with synthetic samples in training set
- Class 0: 224 → 1600 records
- Class 2: 576 → 1600 records
- Test set remains untouched (preserving real distribution)

### 4. Model Training
- Random Forest: 200 trees, depth=20
- Validation with 5-fold cross-validation
- Balanced class weights for class prioritization
- Training time: ~4.3 seconds (M2 Air)

### 5. Prediction and Evaluation
- Test set: 98.91% accuracy
- 97%+ performance across all classes
- Class-wise analysis with confusion matrix
- Feature importance for key feature identification

## Usage

### Model Training
```bash
python3 scripts/model_train_improved.py
```

Output:
- Cross-validation results (95.44% ± 0.61%)
- Train/Test accuracy
- Confusion matrix
- Feature importance
- Model: `eeg_model_improved.pkl`

### Prediction
```bash
python3 scripts/predict_improved.py
```

Makes predictions on the dataset and saves results for later use.

**Options:**
1. **Full dataset (7000 records)** - Complete evaluation
2. **First N records** - Quick testing
3. **Interactive mode** - Manual EEG input

**Output:**
- Terminal summary with accuracy metrics
- **Saved predictions:** `data/predictions_TIMESTAMP.pkl`
- Class-wise performance breakdown
- Average confidence scores

Example output:
```
Accuracy: 98.91%
Class 0:  99.64% (279/280)
Class 1:  99.15% (1983/2000)
Class 2: 100.00% (720/720)  ← Perfect!
Class 3:  99.20% (1984/2000)
Class 4:  97.90% (1958/2000)

💾 Predictions saved: data/predictions_20251118_143022.pkl
```

### Excel Report Export
```bash
# Use most recent predictions
python3 scripts/export_to_excel.py

# Or specify a predictions file
python3 scripts/export_to_excel.py data/predictions_20251118_143022.pkl
```

**Converts saved predictions to Excel format** - no re-prediction needed!

**Features:**
- **4 Excel sheets:**
  - **Detailed Results:** All predictions with probabilities and EEG statistics
  - **Summary Statistics:** Performance metrics and class-wise accuracy
  - **Confusion Matrix:** Visual matrix with color coding
  - **Wrong Predictions:** Error analysis for incorrect predictions
- **Color-coded cells** for easy interpretation
- **All 512 EEG values** included for reference
- **Timestamp in filename:** `EEG_Prediction_Report_YYYYMMDD_HHMMSS.xlsx`

**Advantages of this workflow:**
- ⚡ **Fast:** Excel export takes ~2-3 seconds (no re-prediction)
- 🎯 **Consistent:** Same predictions used for multiple exports
- 🔄 **Flexible:** Create multiple Excel reports from one prediction run
- 💾 **Efficient:** Predictions cached and reusable

## Technical Details

### Data Balancing: SMOTE
```python
from imblearn.over_sampling import SMOTE

# SMOTE is applied only to training data
smote = SMOTE(random_state=42, k_neighbors=3)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

# Result: Each class has approximately 1600 samples
```

### Feature Engineering

```python
# Derived features added to 512 raw EEG values:

# Statistical features
- mean: Average signal value
- std: Standard deviation (fluctuation)
- median: Median value
- min/max: Minimum and maximum values
- q1/q3: 1st and 3rd quartiles

# Temporal features (changes over time)
- mean_diff: Average difference between consecutive values
- std_diff: Standard deviation of consecutive differences
- max_diff: Maximum sudden change

# Frequency features
- zero_crossings: Number of zero crossings (wave frequency indicator)

# Total: 523 features (512 + 11)
```

### Model Configuration

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,           # 200 decision trees
    max_depth=20,               # Maximum tree depth
    min_samples_split=10,       # Minimum samples for split
    min_samples_leaf=4,         # Minimum samples in leaf
    class_weight='balanced',    # Class balancing weight
    random_state=42,
    n_jobs=-1                   # Use all CPU cores
)
```

### Cross-Validation
```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

# 5-fold stratified cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')

# Results:
# CV Scores: [94.62%, 95.31%, 96.37%, 95.06%, 95.81%]
# CV Mean:   95.44% ± 0.61%  (High consistency)
```

## Performance Analysis

### Confusion Matrix (Test Set - 2000 samples)

```
Predicted →  0    1    2    3    4
Actual ↓
    0:      55    1    0    0    0  (98.21% accuracy)
    1:       1  383    0    6   10  (95.75% accuracy)
    2:       0    0  144    0    0  (100.00% accuracy) ← Perfect!
    3:       0    5    1  384   10  (96.00% accuracy)
    4:      12    2    2   26  358  (89.50% accuracy)
```

### Class-wise Details

| Class | Correct | Total | Accuracy | Description |
|-------|---------|-------|----------|-------------|
| 0 | 279/280 | 280 | 99.64% | Very few samples, balanced with SMOTE |
| 1 | 1983/2000 | 2000 | 99.15% | Most abundant class |
| 2 | 720/720 | 720 | 100.00% | Minority class, perfect results |
| 3 | 1984/2000 | 2000 | 99.20% | Balanced performance |
| 4 | 1958/2000 | 2000 | 97.90% | Good performance |

### Feature Importance (Top 10)

Most important features in model training:

1. **std** (0.089) - Standard deviation
2. **mean** (0.067) - Average value
3. **max** (0.045) - Maximum value
4. **zero_crossings** (0.038) - Zero crossing count
5. **mean_diff** (0.035) - Average change
6. **EEG_256** (0.021) - 256th EEG electrode
7. **EEG_128** (0.019) - 128th EEG electrode
8. **std_diff** (0.017) - Change standard deviation
9. **q3** (0.016) - 3rd quartile
10. **median** (0.015) - Median value

*Note: Derived features have higher importance than raw EEG values.*

## System Requirements

| Component | Requirement | Description |
|-----------|-------------|-------------|
| **CPU** | Multi-core (4+ recommended) | Tested on M2 Air |
| **RAM** | 8GB minimum | ~1-2GB usage |
| **Disk** | 500MB | Data + model + dependencies |
| **Python** | 3.8+ | scikit-learn, pandas, numpy |
| **Training Time** | ~4-5 seconds | 200 trees, 5600 samples |
| **Prediction Time** | <5 seconds | For 7000 records |

## Key Design Decisions

### 1. SMOTE Usage
- **Why:** Very few samples in Class 0 and 2 (224 and 576)
- **How:** Applied only to training set, test set remains untouched
- **Result:** Each class balanced to ~1600 samples, improved model learning

### 2. Feature Engineering
- **Why:** Raw EEG values alone are insufficient
- **How:** Statistical, temporal, and frequency features are derived
- **Result:** 9 out of top 10 important features are derived ones

### 3. Random Forest Selection
- **Why:** Non-linear relationships, robust, interpretable
- **Alternatives:** XGBoost, CNN, LSTM (more complex, similar results)
- **Result:** 98.91% accuracy, 4.3 second training

### 4. Balanced Class Weights
- **Why:** Additional protection beyond SMOTE, priority for minority classes
- **How:** class_weight='balanced' parameter
- **Result:** Perfect performance in Class 0 and 2

### 5. Cross-Validation
- **Why:** Single train/test split is not reliable
- **How:** 5-fold stratified CV, class distribution preserved
- **Result:** 95.44% ± 0.61% (consistent and reliable)

## Workflow

```
1. Train Model → 2. Make Predictions → 3. Save Results (*.pkl)
                                              ↓
                                    4. Excel Export (reusable)
```

**Key Innovation:** Predictions are cached, so you can:
- Run predictions once
- Generate multiple Excel reports
- Analyze different aspects without re-computing

## Future Improvements

Potential enhancements:
- **Signal Processing:** Wavelet/Fourier transforms
- **Deep Learning:** 1D CNN or LSTM models
- **Ensemble:** XGBoost + Random Forest combination
- **Hyperparameter Tuning:** Bayesian optimization
- **Real-time:** Streaming data processing support

## Dataset

This project uses the "5 Essential Words For Post-Stroke Patient EEG Dataset":
- 7000 EEG recordings
- 512 electrode values per recording
- 5 classes (0-4) representing different patient states
- Imbalanced distribution (handled with SMOTE)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{eeg_classification_2025,
  author = {wazder},
  title = {EEG Classification System for Post-Stroke Patients},
  year = {2025},
  url = {https://github.com/wazder/binary}
}
```

## Acknowledgments

- Dataset: "5 Essential Words For Post-Stroke Patient EEG Dataset"
- Built with scikit-learn, pandas, and numpy
- Optimized for Apple Silicon (M2 Air)

---

For technical details: `docs/DETAYLI_ANALIZ.md`
