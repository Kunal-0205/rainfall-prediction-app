import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Rainfall Prediction", layout="centered")
st.title("🌧️ Rainfall Prediction App")

df = pd.read_csv("Rainfall.csv")
df.columns = df.columns.str.strip().str.lower()

df['rainfall'] = df['rainfall'].astype(str).str.strip().str.lower()
df['rainfall'] = df['rainfall'].map({'yes': 1, 'no': 0})

df = df.dropna()

X = df[['cloud', 'humidity', 'sunshine']]
y = df['rainfall']

model = LogisticRegression()
model.fit(X, y)

st.subheader("Enter Weather Details")

cloud = st.slider("Cloud (%)", 0, 100, 50)
humidity = st.slider("Humidity (%)", 0, 100, 60)
sunshine = st.slider("Sunshine (hours)", 0, 12, 6)

if st.button("Predict Rainfall"):

    input_data = pd.DataFrame({
        'cloud': [cloud],
        'humidity': [humidity],
        'sunshine': [sunshine]
    })

    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.success("🌧️ Rain Expected")
    else:
        st.success("☀️ No Rain")

    st.write(f"Probability of Rain: {prob[0][1]*100:.2f}%")

    st.write(" --- ")
    st.caption("Made with ❤️")