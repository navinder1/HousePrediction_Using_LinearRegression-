import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import streamlit as st

data = {
    "area":      [850, 1000, 1200, 1350, 1500, 1650, 1800, 2000, 2200, 2500],
    "bedrooms":  [2, 2, 2, 3, 3, 3, 3, 4, 4, 4],
    "age":       [15, 12, 10, 8, 6, 5, 4, 3, 2, 1],
    "price":     [32, 38, 45, 49, 55, 61, 67, 74, 82, 91]
}

df = pd.DataFrame(data)

X = df[["area", "bedrooms", "age"]].values
y = df["price"]

# Training and testing
X_train, X_test, Y_train, Y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, Y_train)

#streamlit

st.title("house prediction")
a=st.number_input("enter any area number")
bd=st.number_input("enter no of bedrooms")
ag=st.number_input("enter no of age")
# New house
val = [[a,bd,ag]]

# Prediction
pred = model.predict(val)



if st.button("Predict Price"):
    st.write("Predicted Price:", pred[0])


    # Prediction on test data
    Y_pred = model.predict(X_test)

    st.write("Evaluation metrics")
    mae = mean_absolute_error(Y_test, Y_pred)
    mse = mean_squared_error(Y_test, Y_pred)
    r2 = r2_score(Y_test, Y_pred)

    st.write("MAE:", mae)
    st.write("MSE:", mse)
    st.write("R2 Score:", r2)

    st.write("Model:", model)
    st.write("Coefficients:", model.coef_)
    st.write("Intercept:", model.intercept_)



