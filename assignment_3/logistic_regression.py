# Logistic Regression

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load dataset
df = pd.read_csv("Diabetes.csv")

# 2. Display dataset
print(df.head())

# 3. Separate input and output
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 4. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# 6. Train the model
model.fit(X_train, y_train)

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# 9. Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 11. Logistic Regression S-shaped curve
# Using Glucose as the single feature for visualization
X_glucose = df[["Glucose"]]
y_outcome = df["Outcome"]

model_curve = LogisticRegression()
model_curve.fit(X_glucose, y_outcome)

# Create values for smooth curve
import numpy as np

x_values = np.linspace(
    df["Glucose"].min(),
    df["Glucose"].max(),
    100
).reshape(-1, 1)

y_probability = model_curve.predict_proba(x_values)[:, 1]

# Plot
plt.scatter(df["Glucose"], y_outcome)
plt.plot(x_values, y_probability)

plt.xlabel("Glucose")
plt.ylabel("Probability of Diabetes")
plt.title("Logistic Regression Curve")
plt.show()