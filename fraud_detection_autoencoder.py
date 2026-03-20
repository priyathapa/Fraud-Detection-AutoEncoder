import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt

# Step 1: Load Dataset
url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)

print("Dataset Loaded Successfully")
print(df.head())
print(df['Class'].value_counts())

# Step 2: Preprocessing
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training data shape:", X_train_scaled.shape)
print("Testing data shape:", X_test_scaled.shape)

# Step 3: Train AutoEncoder
model = AutoEncoder(
    hidden_neuron_list=[30, 16, 8, 16, 30],
    epoch_num=20,
    batch_size=64,
    dropout_rate=0.2,
    verbose=1
)

model.fit(X_train_scaled)

# Step 4: Evaluation
y_test_pred = model.predict(X_test_scaled)
y_test_scores = model.decision_function(X_test_scaled)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, digits=4))

print("\nROC-AUC Score:")
print(roc_auc_score(y_test, y_test_scores))

# Step 5: Visualization
plt.figure(figsize=(10, 5))
plt.hist(y_test_scores, bins=50)
plt.xlabel("Outlier Score")
plt.ylabel("Frequency")
plt.title("Fraud Detection using AutoEncoder (Outlier Scores)")
plt.show()
