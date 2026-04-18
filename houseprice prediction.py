import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    'area': [1000, 1500, 2000, 2500, 3000],
    'bedrooms': [2, 3, 3, 4, 4],
    'age': [10, 5, 3, 2, 1],
    'price': [20, 30, 40, 50, 60]  # in lakhs
}

df = pd.DataFrame(data)

# Features and target
X = df[['area', 'bedrooms', 'age']]
y = df['price']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predicted_price = model.predict([[2200, 3, 4]])
print("Predicted Price:", predicted_price)
