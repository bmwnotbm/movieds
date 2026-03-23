import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==============================
# CONFIG
# ==============================
st.set_page_config(page_title="Movie ML App", layout="wide")

# ==============================
# STYLE (Custom CSS)
# ==============================
st.markdown("""
<style>
body {
    background-color: #0e1117;
    color: #ffffff;
}
.block-container {
    padding-top: 2rem;
}
.card {
    background-color: #161b22;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.4);
}
.title {
    font-size: 32px;
    font-weight: 600;
}
.subtitle {
    color: #8b949e;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# LOAD MODEL
# ==============================
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
features = joblib.load("models/features.pkl")

# ==============================
# HEADER
# ==============================
st.markdown('<div class="title">Movie Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict whether a movie is worth watching</div>', unsafe_allow_html=True)

st.divider()

# ==============================
# LAYOUT
# ==============================
col1, col2 = st.columns([1, 1])

# INPUT PANEL (FILL FORM STYLE)
# ==============================
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("Input Features")

    vote_count = st.text_input("Vote Count", "500")
    runtime = st.text_input("Runtime (minutes)", "100")
    popularity = st.text_input("Popularity", "10")
    revenue = st.text_input("Revenue", "1000000")
    budget = st.text_input("Budget", "1000000")

    genre = st.selectbox("Genre", [
        "Action","Comedy","Drama","Horror","Romance",
        "Thriller","Animation","Crime","Adventure","unknown"
    ])

    predict_btn = st.button("Predict")

    st.markdown('</div>', unsafe_allow_html=True)

# ==============================
# RESULT PANEL
# ==============================
# ==============================
# RESULT PANEL (COLOR DYNAMIC)
# ==============================
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("Prediction Result")

    if predict_btn:

        # create input
        input_dict = {col: 0 for col in features}

        input_dict["vote_count"] = vote_count
        input_dict["runtime"] = runtime
        input_dict["popularity"] = popularity
        input_dict["revenue"] = revenue
        input_dict["budget"] = budget

        genre_col = f"main_genre_{genre}"
        if genre_col in input_dict:
            input_dict[genre_col] = 1

        input_df = pd.DataFrame([input_dict])

        # predict
        try:
            input_scaled = scaler.transform(input_df)
            prob = model.predict_proba(input_scaled)[0][1]
        except:
            prob = model.predict_proba(input_df)[0][1]

        # ==============================
        # COLOR LOGIC
        # ==============================
        if prob > 0.7:
            color = "#2ecc71"   # green
            text = "Worth Watching"
        elif prob > 0.4:
            color = "#f1c40f"   # yellow
            text = "Average"
        else:
            color = "#e74c3c"   # red
            text = "Not Recommended"

        # ==============================
        # UI OUTPUT
        # ==============================
        st.markdown(f"""
        <div style="
            background-color:{color};
            padding:20px;
            border-radius:10px;
            text-align:center;
            font-size:24px;
            font-weight:600;
            color:black;
        ">
            {text}
        </div>
        """, unsafe_allow_html=True)

        st.metric("Probability", f"{prob:.2f}")
        st.progress(int(prob * 100))

    else:
        st.write("Enter input values and click Predict")

    st.markdown('</div>', unsafe_allow_html=True)

# ==============================
# FOOTER
# ==============================
st.divider()
st.caption("Model prediction based on machine learning. Results are not guaranteed.")