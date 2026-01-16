# House Price Prediction using Linear Regression

import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("data.csv")

X = data[["size"]]
y = data["price"]

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Predict price
size = int(input("Enter house size (sq ft): "))
predicted_price = model.predict([[size]])

print("Predicted House Price:", int(predicted_price[0]))
