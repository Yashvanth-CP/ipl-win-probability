
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="BOUNDARY | IPL Analytics",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""

/
<style>
* FORCE DARK TEXT ON WHITE BACKGROUNDS */

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F5F4EF;
    color: #182B26;
}

.block-container {
    max-width: 1100px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #172C26;
}

section[data-testid="stSidebar"] * {
    color: #F5F4EF;
}

/* Main headings */
h1, h2, h3 {
    color: #172C26 !important;
}

/* FIX: Widget labels */
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label,
.stApp [data-testid="stWidgetLabel"] span {
    color: #263B30 !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* Input and dropdown backgrounds */
.stApp div[data-baseweb="select"] > div,
.stApp div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #D9DED6 !important;
    border-radius: 8px !important;
    min-height: 40px !important;
    box-shadow: none !important;
}

/* Input text */
.stApp div[data-baseweb="select"] *,
.stApp div[data-baseweb="input"] input {
    color: #263B30 !important;
    font-size: 14px !important;
}

/* Number input buttons */
.stApp div[data-testid="stNumberInput"] button {
    background-color: #F0F2EC !important;
    color: #263B30 !important;
    border: none !important;
    min-height: 38px !important;
}

/* Compact spacing */
.stApp div[data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}

.stApp div[data-testid="stNumberInput"],
.stApp div[data-testid="stSelectbox"] {
    margin-bottom: 0.25rem;
}

/* Hero section */
.hero {
    background: #172C26;
    padding: 25px 30px;
    border-radius: 13px;
    color: #F5F4EF;
    margin-bottom: 24px;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: 36px;
    color: #FFFFFF !important;
}

.hero p {
    color: #D0D9D1;
    font-size: 14px;
}

/* Section title */
.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    color: #172C26;
    margin: 12px 0;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5E3DA;
    padding: 13px;
    border-radius: 10px;
}

/* Prediction button */
div.stButton > button {
    background-color: #315D43;
    color: white;
    border-radius: 8px;
    border: none;
    min-height: 42px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #244A34;
    color: white;
}

hr {
    border-color: #E2E0D7;
}


/* Metric labels */
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricLabel"] *,
.stApp [data-testid="stMetricLabel"] p {
    color: #526157 !important;
    opacity: 1 !important;
}

/* Metric values */
.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricValue"] *,
.stApp [data-testid="stMetricValue"] div {
    color: #172C26 !important;
    opacity: 1 !important;
}

/* Metric delta and descriptions */
.stApp [data-testid="stMetricDelta"],
.stApp [data-testid="stMetricDelta"] * {
    color: #477C55 !important;
}

/* General text */
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {
    color: #263B30;
}

/* Chart container */
.stApp [data-testid="stPlotlyChart"] {
    background-color: #FFFFFF;
    border-radius: 12px;
    padding: 8px;
}

/* Captions */
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] * {
    color: #68756C !important;
}


/* SIDEBAR TEXT VISIBILITY */

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {
    color: #F5F4EF !important;
    opacity: 1 !important;
}

/* Navigation labels */
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    color: #D8E0D8 !important;
}

/* Radio button labels */
section[data-testid="stSidebar"] .stRadio label {
    color: #F5F4EF !important;
    font-weight: 500 !important;
}

/* Sidebar separators */
section[data-testid="stSidebar"] hr {
    border-color: #52675B !important;
}

/* Sidebar captions */
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #B8C5BA !important;
}


</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("artifacts/ipl_model.joblib")


try:
    artifacts = load_model()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    FEATURES = artifacts["features"]
    metrics = artifacts["metrics"]

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🏏 BOUNDARY")
    st.caption("IPL MATCH ANALYTICS")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Match Predictor",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.caption("MACHINE LEARNING MODEL")
    st.markdown("**Logistic Regression**")
    st.caption("Historical IPL match data")


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>BOUNDARY</h1>
    <p>IPL WIN PROBABILITY ANALYTICS</p>
    <p>Understand the game. Analyze the numbers. Estimate the outcome.</p>
</div>
""", unsafe_allow_html=True)


# ====================================================
# MATCH PREDICTOR
# ====================================================

if page == "Match Predictor":

    st.markdown(
        '<div class="section-title">Match Situation</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the current second-innings match details "
        "to estimate the chasing team's winning probability."
    )

 
    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:

        batting_team = st.selectbox(
            "Chasing Team",
            [
                "Chennai Super Kings",
                "Mumbai Indians",
                "Royal Challengers Bengaluru",
                "Kolkata Knight Riders",
                "Rajasthan Royals",
                "Sunrisers Hyderabad",
                "Delhi Capitals",
                "Punjab Kings",
                "Gujarat Titans",
                "Lucknow Super Giants"
            ]
        )

        target = st.number_input(
            "Target Score",
            min_value=1,
            max_value=500,
            value=180
        )

        current_score = st.number_input(
            "Current Score",
            min_value=0,
            max_value=500,
            value=100
        )

    with col2:

        bowling_team = st.selectbox(
            "Bowling Team",
            [
                "Mumbai Indians",
                "Chennai Super Kings",
                "Royal Challengers Bengaluru",
                "Kolkata Knight Riders",
                "Rajasthan Royals",
                "Sunrisers Hyderabad",
                "Delhi Capitals",
                "Punjab Kings",
                "Gujarat Titans",
                "Lucknow Super Giants"
            ]
        )

        wickets_fallen = st.number_input(
            "Wickets Fallen",
            min_value=0,
            max_value=10,
            value=3
        )

        overs_completed = st.number_input(
            "Completed Overs",
            min_value=0,
            max_value=19,
            value=12
        )

        balls_in_over = st.number_input(
            "Balls Completed in Current Over",
            min_value=0,
            max_value=5,
            value=0
        )

    st.caption(
        "Enter completed overs separately from balls. "
        "For example, 15 overs and 2 balls means 15.2 overs."
    )

    st.divider()

    predict = st.button(
        "⚡ Predict Win Probability",
        use_container_width=True
    )

    if predict:

        total_balls = overs_completed * 6 + balls_in_over
        balls_left = 120 - total_balls
        runs_left = target - current_score
        wickets_left = 10 - wickets_fallen

        if batting_team == bowling_team:
            st.error("Select two different teams.")

        elif current_score >= target:
            st.error(
                "The target has already been reached. "
                "Enter an unfinished chase."
            )

        elif total_balls >= 120:
            st.error("The standard 20-over innings has ended.")

        elif runs_left <= 0:
            st.error("Invalid target and current score.")

        else:

            overs_bowled = total_balls / 6

            crr = (
                current_score / overs_bowled
                if overs_bowled > 0 else 0
            )

            rrr = runs_left / (balls_left / 6)

            # Maintain original feature order
            input_data = pd.DataFrame(
                [[
                    runs_left,
                    balls_left,
                    wickets_left,
                    crr,
                    rrr
                ]],
                columns=FEATURES
            )

            scaled_input = scaler.transform(input_data)

            win_probability = model.predict_proba(
                scaled_input
            )[0]

            # Class 1 represents a chasing-team win
            class_index = list(model.classes_).index(1)

            chasing_probability = (
                win_probability[class_index] * 100
            )

            bowling_probability = 100 - chasing_probability

            st.session_state["prediction"] = {
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "chasing_probability": chasing_probability,
                "bowling_probability": bowling_probability,
                "runs_left": runs_left,
                "balls_left": balls_left,
                "wickets_left": wickets_left,
                "crr": crr,
                "rrr": rrr
            }

    # ---------------- DISPLAY RESULT ----------------

    if "prediction" in st.session_state:

        result = st.session_state["prediction"]

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Prediction Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"### {result['batting_team']} vs "
            f"{result['bowling_team']}"
        )

        left, right = st.columns(2)

        with left:
            st.metric(
                "Chasing Team Win Probability",
                f"{result['chasing_probability']:.2f}%"
            )

        with right:
            st.metric(
                "Bowling Team Win Probability",
                f"{result['bowling_probability']:.2f}%"
            )

        # Probability chart

        fig = go.Figure(
            go.Bar(
                x=[
                    result["chasing_probability"],
                    result["bowling_probability"]
                ],
                y=[
                    result["batting_team"],
                    result["bowling_team"]
                ],
                orientation="h",
                marker_color=["#477C55", "#D2A85A"],
                text=[
                    f"{result['chasing_probability']:.1f}%",
                    f"{result['bowling_probability']:.1f}%"
                ],
                textposition="auto"
            )
        )

        
        fig.update_layout(
        title=dict(
            text="Winning Probability Comparison",
            font=dict(size=19, color="#172C26")
        ),
        xaxis=dict(
            title="Win Probability (%)",
            range=[0, 100],
            tickfont=dict(color="#526157"),
            title_font=dict(color="#263B30")
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(color="#263B30")
        ),
        font=dict(
            family="DM Sans",
            color="#263B30",
            size=13
        ),
        height=300,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=15, r=20, t=55, b=40)
                        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Match Statistics")

        a, b, c, d, e = st.columns(5)

        a.metric("Runs Left", result["runs_left"])
        b.metric("Balls Left", result["balls_left"])
        c.metric("Wickets Left", result["wickets_left"])
        d.metric("Current RR", f"{result['crr']:.2f}")
        e.metric("Required RR", f"{result['rrr']:.2f}")

        st.caption(
            "Prediction generated using your trained "
            "Logistic Regression model. This is an estimate, "
            "not a guaranteed match outcome."
        )


# ====================================================
# MODEL PERFORMANCE
# ====================================================

elif page == "Model Performance":

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Evaluation results from the held-out test dataset."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    b.metric(
        "Log Loss",
        f"{metrics['log_loss']:.4f}"
    )

    c.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.4f}"
    )

    st.markdown("### Model Coefficient Analysis")

    coefficients = model.coef_[0]

    coefficient_df = pd.DataFrame({
        "Feature": FEATURES,
        "Coefficient": coefficients
    }).sort_values("Coefficient")

    fig = go.Figure(
        go.Bar(
            x=coefficient_df["Coefficient"],
            y=coefficient_df["Feature"],
            orientation="h",
            marker_color=[
                "#B87942" if x < 0 else "#477C55"
                for x in coefficient_df["Coefficient"]
            ]
        )
    )

    
    fig.update_layout(
        title=dict(
            text="Logistic Regression Model Coefficients",
            font=dict(
                family="DM Sans",
                size=20,
                color="#172C26"
            )
        ),
        xaxis=dict(
            title=dict(
                text="Coefficient Value",
                font=dict(color="#263B30", size=13)
            ),
            tickfont=dict(color="#526157", size=12),
            zeroline=True,
            zerolinecolor="#A9B4AA",
            gridcolor="#E9EAE4"
        ),
        yaxis=dict(
            title="Input Features",
            tickfont=dict(color="#263B30", size=13),
            automargin=True
        ),
        font=dict(
            family="DM Sans",
            color="#263B30",
            size=13
        ),
        height=380,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=35, r=25, t=65, b=55)
    )


    st.plotly_chart(fig, use_container_width=True)


# ====================================================
# ABOUT PROJECT
# ====================================================

elif page == "About Project":

    st.markdown(
        '<div class="section-title">About the Project</div>',
        unsafe_allow_html=True
    )

    st.write("""
    IPL Win Probability Prediction is a Machine Learning
    project that estimates the probability of a chasing team
    winning an ongoing IPL match.

    The system uses historical IPL match and delivery data
    to train a Logistic Regression classification model.
    """)

    st.markdown("### Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Logistic Regression
    - Streamlit
    - Plotly
    """)

    st.markdown("### Input Features")

    st.write(", ".join(FEATURES))

    st.markdown("### Model Evaluation")

    st.write(
        "The model is evaluated using Accuracy, "
        "Log Loss, and ROC-AUC."
    )

st.divider()

st.caption(
    "BOUNDARY | IPL Win Probability Prediction | "
    "Academic Machine Learning Project"
)
