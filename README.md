# Fraud Detection using AutoEncoder (PyOD)

##  Project Overview
This project implements a fraud detection model using an AutoEncoder from the PyOD library. The goal is to identify anomalous (fraudulent) credit card transactions based on reconstruction error.



##  Dataset
The dataset used is the anonymized credit card fraud dataset originally provided on Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

It contains transactions labeled as:
- 0 → Normal transactions
- 1 → Fraudulent transactions

The dataset is highly imbalanced, making it suitable for anomaly detection techniques.


##  Technologies Used
- Python
- PyOD (AutoEncoder)
- Pandas
- NumPy
- Scikit-learn
- Matplotlib


##  Methodology
1. **Data Loading**
   - Dataset loaded using Pandas

2. **Data Preprocessing**
   - Features and labels separated
   - Train-test split (80/20)
   - Data scaling using StandardScaler

3. **Model Training**
   - AutoEncoder trained on normal patterns

4. **Model Evaluation**
   - Confusion Matrix
   - Classification Report
   - ROC-AUC Score

5. **Visualization**
   - Histogram of outlier scores


##  Results
- The model achieved a high ROC-AUC score (~0.96)
- Most normal transactions were correctly identified
- Fraud detection recall was strong, though precision was lower due to class imbalance


##  How to Run
1. Install required libraries:
```bash
pip install pyod pandas numpy scikit-learn matplotlib tensorflow
```

2. Run the python script
```bash
   python fraud_detection_autoencoder.py
