import streamlit as st
import pandas as pd
import numpy as np
import joblib

# load model
model = joblib.load("diamond_xgboost.pkl")

st.title("Diamond Price Prediction 💎")
st.write("Prediksi harga berlian menggunakan Machine Learning (XGBoost)")

# input user
carat = st.number_input("Carat", 0.0, 5.0, 0.5)

cut = st.selectbox("Cut", ["Fair","Good","Very Good","Premium","Ideal"])
color = st.selectbox("Color", ["D","E","F","G","H","I","J"])
clarity = st.selectbox("Clarity", ["I1","SI2","SI1","VS2","VS1","VVS2","VVS1","IF"])

depth = st.number_input("Depth", 50.0, 70.0, 60.0)
table = st.number_input("Table", 50.0, 70.0, 55.0)

x = st.number_input("Length (x)", 0.0, 10.0, 5.0)
y = st.number_input("Width (y)", 0.0, 10.0, 5.0)
z = st.number_input("Depth (z)", 0.0, 10.0, 3.0)

# encoding manual (harus sama seperti training)
cut_map = {"Fair":0,"Good":1,"Very Good":2,"Premium":3,"Ideal":4}
color_map = {"D":0,"E":1,"F":2,"G":3,"H":4,"I":5,"J":6}
clarity_map = {"I1":0,"SI2":1,"SI1":2,"VS2":3,"VS1":4,"VVS2":5,"VVS1":6,"IF":7}

if st.button("Predict Price"):

    cut_enc = cut_map[cut]
    color_enc = color_map[color]
    clarity_enc = clarity_map[clarity]

    data = np.array([[carat, cut_enc, color_enc, clarity_enc, depth, table, x, y, z]])

    prediction = model.predict(data)

    st.success(f"Estimated Diamond Price: ${prediction[0]:,.2f}")