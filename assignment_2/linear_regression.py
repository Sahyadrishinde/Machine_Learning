import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Generate sample data (e.g., predicting Salary based on Experience)
np.random.seed(42)
X = 2 * np.random.rand(100, 1)  # Independent variable (Years of Experience)
y = 4 + 3 * X + np.random.randn(100, 1)  # Dependent variable (Salary in $10k)

# 2. Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Make predictions on the test set
y_pred = model.predict(X_test)

# 5. Evaluate the model performance
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Intercept (b0): {model.intercept_[0]:.4f}")
print(f"Coefficient/Slope (b1): {model.coef_[0][0]:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared Score (R²): {r2:.4f}")

# 6. Visualize the results
plt.scatter(X_test, y_test, color='blue', label='Actual Data')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
plt.title('Linear Regression Model')
plt.xlabel('Experience (Years)')
plt.ylabel('Salary ($10k)')
plt.legend()
plt.show()