# =========================================
# ⚽ Football Match Prediction App
# =========================================

import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import os
import plotly.express as px

# -----------------------------
# 1. Load data and model
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # current script directory
matches_path = os.path.join(BASE_DIR, "Matches.csv")

# Load match data
matches = pd.read_csv(matches_path, low_memory=False)
all_teams = pd.concat([matches["HomeTeam"], matches["AwayTeam"]]).unique()
all_teams.sort()

# Label encoder for teams
team_encoder = LabelEncoder()
team_encoder.fit(all_teams)

# Load trained model
MODEL_PATH = os.path.join(BASE_DIR, "football_model.h5")
model = load_model(MODEL_PATH, compile=False)

# -----------------------------
# 2. Prediction function
# -----------------------------
def predict_match(home_team, away_team):
    home_id = team_encoder.transform([home_team])
    away_id = team_encoder.transform([away_team])
    
    # Predict score and probabilities
    score_pred, result_pred = model.predict([home_id, away_id], verbose=0)
    
    result_labels = ["Home Win", "Away Win", "Draw"]
    result_probs = {label: float(prob) for label, prob in zip(result_labels, result_pred[0])}
    
    return {
        "home_team": home_team,
        "away_team": away_team,
        "predicted_home_goals": float(score_pred[0][0]),
        "predicted_away_goals": float(score_pred[0][1]),
        "result_probabilities": result_probs
    }

# -----------------------------
# 3. Streamlit UI
# -----------------------------
st.set_page_config(page_title="Football Match Prediction", page_icon="⚽", layout="centered")

st.title("⚽ Football Match Prediction")
st.markdown("### Predict the outcome and score for any football match")

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("🏠 Select Home Team", all_teams, index=0)
with col2:
    away_team = st.selectbox("🚩 Select Away Team", all_teams, index=1)

if st.button("🔮 Predict Match"):
    if home_team == away_team:
        st.warning("Home team and Away team cannot be the same!")
    else:
        prediction = predict_match(home_team, away_team)

        st.markdown("---")
        st.subheader(f"📊 Prediction: **{prediction['home_team']} vs {prediction['away_team']}**")

        # Display expected goals
        st.metric(label=f"{prediction['home_team']} Expected Goals", 
                  value=f"{prediction['predicted_home_goals']:.2f}")
        st.metric(label=f"{prediction['away_team']} Expected Goals", 
                  value=f"{prediction['predicted_away_goals']:.2f}")

        # Prepare data for probability chart
        probs = prediction["result_probabilities"]
        prob_df = pd.DataFrame({
            "Outcome": list(probs.keys()),
            "Probability (%)": [p * 100 for p in probs.values()]
        })

        # Bar chart for probabilities
        fig = px.bar(
            prob_df,
            x="Outcome",
            y="Probability (%)",
            color="Outcome",
            title="Match Outcome Probabilities",
            text="Probability (%)",
            color_discrete_map={
                "Home Win": "#1f77b4",
                "Away Win": "#d62728",
                "Draw": "#2ca02c"
            }
        )
        fig.update_traces(texttemplate="%{y:.1f}%", textposition="outside")
        fig.update_layout(yaxis_range=[0, 100], showlegend=False)

        st.plotly_chart(fig, use_container_width=True)







