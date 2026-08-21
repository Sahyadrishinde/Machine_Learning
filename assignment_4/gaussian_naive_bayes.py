# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# 2. Read data
df = pd.read_csv("Diabetes.csv")

print("Algorithm: Gaussian Naive Bayes")
print("Evaluation Metric: Confusion Matrix")


# 3. EDA
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Values:", df.duplicated().sum())

print("\nOutcome Count:")
print(df["Outcome"].value_counts())


# 4. Train-Test-Split
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# 5. Model Training
model = GaussianNB()
model.fit(X_train, y_train)

print("\nModel training completed.")


# 6. Prediction
y_pred = model.predict(X_test)

print("\nPrediction completed.")


# 7. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# Display Confusion Matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot()
plt.title("Gaussian Naive Bayes - Confusion Matrix")
plt.show()