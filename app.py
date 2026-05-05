import streamlit as st
import pandas as pd
import joblib
import glob

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="Smart Nutrition Analyzer",
    page_icon="🍔",
    layout="centered"
)

# -------------------------
# CUSTOM CSS
# -------------------------
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}
.stButton>button {
    background: linear-gradient(90deg,#ff4b2b,#ff416c);
    color:white;
    border:none;
    padding:12px 25px;
    border-radius:10px;
    font-size:16px;
    font-weight:bold;
    width:100%;
}
.stButton>button:hover {
    transform:scale(1.03);
    transition:0.3s;
}
.metric-box {
    padding:15px;
    border-radius:12px;
    background:#1e293b;
    margin:10px 0;
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# LOAD MODEL + DATASET
# -------------------------
model = joblib.load("models/calorie_model.pkl")

files = glob.glob("FINAL FOOD DATASET/*.csv")
df = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)

# -------------------------
# TITLE
# -------------------------
st.markdown("<h1 style='text-align:center;'>🍔 Smart Nutrition Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;'>AI Powered Food Calorie Prediction & Health Insights</p>", unsafe_allow_html=True)

st.divider()

# -------------------------
# INPUTS
# -------------------------
food_name = st.selectbox("🍽 Select Food Item", df["Food Items"].unique())

quantity = st.slider("⚖ Select Quantity (grams)", 50, 500, 100)

# -------------------------
# BUTTON
# -------------------------
if st.button("🚀 Analyze Food"):

    row = df[df["Food Items"] == food_name].iloc[0]

    factor = quantity / 100

    carbs = row["Carbs"] * factor
    protein = row["Protein(g)"] * factor
    fat = row["Fat(g)"] * factor
    sugar = row["Freesugar(g)"] * factor
    fibre = row["Fibre(g)"] * factor
    chol = row["Cholestrol(mg)"] * factor
    calcium = row["Calcium(mg)"] * factor

    data = pd.DataFrame([{
        "Carbs": carbs,
        "Protein(g)": protein,
        "Fat(g)": fat,
        "Freesugar(g)": sugar,
        "Fibre(g)": fibre,
        "Cholestrol(mg)": chol,
        "Calcium(mg)": calcium,
        "caloric_density": fat*9 + protein*4 + carbs*4,
        "fat_ratio": fat/(fat+protein+carbs+1e-6),
        "protein_ratio": protein/(fat+protein+carbs+1e-6)
    }])

    prediction = model.predict(data)[0]

    st.success(f"🔥 Predicted Calories: {prediction:.2f} kcal")

    # Health Status
    if prediction < 100:
        st.info("🥗 Low Calorie Food")
    elif prediction < 300:
        st.warning("🍛 Moderate Calorie Food")
    else:
        st.error("🍔 High Calorie Food")

    # Advice
    if sugar > 15:
        st.warning("⚠ High Sugar Content")
    elif fat > 20:
        st.warning("⚠ High Fat Content")
    else:
        st.success("✅ Balanced Nutritional Profile")

    st.divider()

    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Protein", f"{protein:.2f} g")
    col2.metric("Carbs", f"{carbs:.2f} g")
    col3.metric("Fat", f"{fat:.2f} g")

    # Progress bars
    st.subheader("📊 Nutritional Breakdown")

    st.write("Protein")
    st.progress(min(int(protein*2),100))

    st.write("Carbs")
    st.progress(min(int(carbs),100))

    st.write("Fat")
    st.progress(min(int(fat*2),100))