import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
st.set_page_config(page_title="Traffic Congestion Prediction", layout="wide")
st.title("🚦 Traffic Travel Time Prediction Dashboard")

st.write("This dashboard predicts travel time based on traffic conditions.")

data = {
    "traffic_volume": [200, 400, 300, 500, 600, 350, 450, 250],
    "avg_speed": [60, 40, 50, 35, 30, 55, 45, 65],
    "distance_km": [5, 5, 5, 5, 5, 5, 5, 5],
    "travel_time_min": [6, 10, 8, 12, 14, 7, 9, 5]
}

df = pd.DataFrame(data)

X = df[["traffic_volume", "avg_speed", "distance_km"]]
y = df["travel_time_min"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

st.subheader("📊 Model Performance")
st.write("MAE:", mean_absolute_error(y_test, y_pred))
st.write("R2 Score:", r2_score(y_test, y_pred))

st.sidebar.header("Enter Traffic Details")

traffic_volume = st.sidebar.slider("Traffic Volume", 100, 1000, 450)
avg_speed = st.sidebar.slider("Average Speed (km/h)", 10, 100, 40)
distance_km = st.sidebar.slider("Distance (km)", 1, 20, 5)

if st.sidebar.button("Predict Travel Time"):

    new_data = [[traffic_volume, avg_speed, distance_km]]
    predicted_time = model.predict(new_data)

    st.subheader("🚗 Predicted Travel Time")
    st.success(f"Estimated Travel Time: {predicted_time[0]:.2f} minutes")
