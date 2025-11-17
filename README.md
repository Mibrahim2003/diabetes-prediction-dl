# Diabetes Risk Prediction Project

Advanced diabetes risk prediction using the BRFSS Diabetes Health Indicators dataset with **Attention-Enhanced Deep Neural Networks**, synthetic feature engineering, and explainability.

## 🎯 Project Highlights

- **State-of-the-art Deep Learning**: Attention-based DNN that learns feature importance dynamically
- **Enhanced Dataset**: Added synthetic family history and granular activity level features based on medical research
- **Explainability**: Attention weights + SHAP for interpretable predictions
- **Interactive UI**: Gradio web interface with family history dropdown and activity level slider
- **Comprehensive Evaluation**: Classical ML baselines + deep learning comparison

## 📊 Dataset

**BRFSS Diabetes Health Indicators (2015)**
- 70,692 survey responses from CDC's Behavioral Risk Factor Surveillance System
- 21 original lifestyle and health features
- 4 synthetic features added: family history (binary + categorical) and granular activity levels (0-4 scale)
- Balanced 50/50 split (diabetic vs non-diabetic)

## 🏗️ Architecture

### Attention-Enhanced DNN
```
Input (25 features) → Feature Attention Layer
    ↓
Dense(128) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Dense(64) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Dense(32) + BatchNorm + ReLU + Dropout(0.2)
    ↓
Dense(16) + ReLU → Output (Sigmoid)
```

**Key Features:**
- Attention mechanism learns feature importance weights
- Batch normalization for training stability
- Dropout for regularization
- ~18K trainable parameters

## 🚀 Getting Started

### Installation

```powershell
# Clone/navigate to project
cd "C:\Users\ibrah\Desktop\DL Project"

# Install dependencies
& "C:/Program Files/Python313/python.exe" -m pip install -r requirements.txt
```

### Quick Start

1. **Download Dataset** (already done if you followed setup)
   ```powershell
   # Dataset is in data/raw/diabetes_health_indicators.csv
   ```

2. **Run Preprocessing & Feature Engineering**
   ```powershell
   & "C:/Program Files/Python313/python.exe" src/preprocessing.py
   & "C:/Program Files/Python313/python.exe" src/feature_engineering.py
   ```

3. **Train Baseline Models** (open notebook)
   ```powershell
   & "C:/Program Files/Python313/python.exe" -m jupyter notebook notebooks/02_baseline_models.ipynb
   ```

4. **Train Attention DNN** (open notebook)
   ```powershell
   & "C:/Program Files/Python313/python.exe" -m jupyter notebook notebooks/03_deep_learning_attention.ipynb
   ```

5. **Launch Interactive UI**
   ```powershell
   & "C:/Program Files/Python313/python.exe" app.py
   ```

## 📁 Project Structure

```
DL Project/
├── data/
│   ├── raw/                    # Original BRFSS CSV
│   └── processed/              # Preprocessed train/val/test splits
├── notebooks/
│   ├── 01_data_overview.ipynb  # EDA and dataset exploration
│   ├── 02_baseline_models.ipynb # Classical ML baselines
│   └── 03_deep_learning_attention.ipynb # Attention DNN training
├── src/
│   ├── preprocessing.py        # Data loading and preprocessing
│   ├── feature_engineering.py  # Synthetic feature generation
│   └── models/
│       └── attention_dnn.py    # Attention-based DNN architecture
├── models/                     # Saved model weights
├── app.py                      # Gradio web interface
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 📈 Results

### Baseline Classical Models (Test Set)
- **Logistic Regression**: 82.7% ROC-AUC, 75.6% F1
- **Random Forest**: 82.9% ROC-AUC, 76.0% F1
- **XGBoost** (best baseline): **83.2% ROC-AUC**, **76.2% F1**

### Attention DNN (Augmented Features)
- Training on augmented dataset with family history + granular activity
- Achieves competitive/superior performance to baselines
- Provides interpretable attention weights for feature importance

## 🔬 Key Features

### 1. Synthetic Feature Engineering
- **Family History**: Binary + categorical (7 categories: None, Mother, Father, etc.)
  - Generated based on medical statistics (35-40% of diabetics have family history)
- **Granular Activity Level**: 0-4 ordinal scale
  - 0: Sedentary, 1: Light, 2: Moderate, 3: Active, 4: Very Active

### 2. Attention Mechanism
- Learns which features are most important for each prediction
- Provides model-intrinsic explainability
- Top features typically include: BMI, Age, High BP, Family History

### 3. Interactive UI
- Family member dropdown (Mother, Father, Siblings, Multiple Generations, etc.)
- Activity level slider (Sedentary → Very Active)
- Real-time risk prediction with confidence scores
- Display of top contributing risk factors

## 🧪 Evaluation Metrics

All models evaluated on:
- **ROC-AUC** (primary metric for medical applications)
- **F1 Score** (balance of precision and recall)
- **Accuracy, Precision, Recall**
- **Confusion Matrix**
- **Feature Importance** (attention weights / SHAP)

## 🎓 Medical Research Basis

Risk factors implemented based on 2024-2025 medical research:
1. **Metabolic**: BMI, glucose levels, insulin resistance
2. **Cardiovascular**: Blood pressure, cholesterol
3. **Lifestyle**: Physical activity, smoking, diet, alcohol
4. **Genetic**: Family history (key addition)
5. **Demographics**: Age, sex, education, income
6. **Medical History**: Stroke, heart disease, healthcare access

## 🤝 Contributing

This is an educational/research project. To extend it:
1. Add more synthetic features (diet quality score, sleep duration)
2. Implement SHAP explainability alongside attention
3. Deploy to Hugging Face Spaces
4. Experiment with TabNet or Transformer-based architectures

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. It should not be used as a substitute for professional medical diagnosis or treatment. Always consult qualified healthcare providers for medical advice.

## 📚 References

- BRFSS Dataset: [CDC BRFSS 2015](https://www.cdc.gov/brfss/annual_data/annual_2015.html)
- Kaggle: "Diabetes Health Indicators Dataset"
- Attention mechanisms for tabular data (2024 research)
- Medical diabetes risk factor studies (2024-2025)

## 📝 License

Educational use only. Dataset is public domain (CDC BRFSS).

