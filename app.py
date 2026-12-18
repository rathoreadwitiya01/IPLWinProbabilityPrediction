import streamlit as st
import pickle
import pandas as pd

cities = pickle.load(open('cities.pkl', 'rb'))
cities.sort()
pipe = pickle.load(open('pipe.pkl', 'rb'))
teams = pickle.load(open('teams.pkl', 'rb'))
teams.sort()

st.header("IPL Team Win Prediction")
batting_team = st.selectbox('Select Batting Team', teams)
bowling_team = st.selectbox('Select Bowling Team', teams)
city = st.selectbox('Select City', cities)

target = st.number_input("Target")
current_score = st.number_input("Current Score")
wickets = st.number_input("Wickets")
overs = st.number_input("Overs Completed")

if st.button("Predict"):
    balls_left = 120 - (6 * overs)
    runs_left = target - current_score
    crr = (current_score) / (overs)
    rrr = (runs_left * 6) / (balls_left)
    wickets = 10 - wickets

    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [city],
        'total_runs_y': [target],
        'runs_left': [runs_left],
        'balls_left': [balls_left],
        'wickets': [wickets],
        'crr': [crr],
        'rrr': [rrr]
    })

    st.table(input_df)

    result = pipe.predict_proba(input_df)
    win = result[0][0] 
    loss = result[0][1]

    st.text(bowling_team + " Prob: "  + str(round(win * 100)) + '%')
    st.text(batting_team + " Prob: "  + str(round(loss * 100)) + '%')