import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("1.01.Simple linear regression.csv")

st.title("Simple Linear Regression")

st.write(df.head())

X = df[['Hours']]
y = df['Scores']

model = LinearRegression()
model.fit(X, y)

hours = st.number_input("Enter hours studied", min_value=0.0, max_value=10.0)

if st.button("Predict Score"):
    prediction = model.predict(pd.DataFrame([[hours]], columns=['Hours']))
    st.write("Predicted Score:", float(prediction[0]))
