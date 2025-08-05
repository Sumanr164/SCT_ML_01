
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Sample dataset
data = pd.DataFrame({
    'square_feet': [1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200],
    'bedrooms':     [3,    3,    3,    4,    4,    4,    5,    5],
    'bathrooms':    [2,    2,    2,    3,    3,    3,    4,    4],
    'price':        [300000, 320000, 340000, 360000, 380000, 400000, 420000, 440000]
})

# Features (input) and target (output)
X = data[['square_feet', 'bedrooms', 'bathrooms']]
y = data['price']

# Splitting data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Creating and training the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Making predictions on test set
y_pred = model.predict(X_test)

# Evaluation metrics
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("R-squared Score (R²):", r2_score(y_test, y_pred))
print("Model Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)

# Visualization: Actual vs Predicted Prices
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', linestyle='--')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.show()
