"""
IPL live win probability (chasing team) using Logistic Regression.

Files needed in the same folder (from Kaggle "IPL complete dataset"):
    matches.csv      -> one row per match
    deliveries.csv   -> one row per ball

Run:  python ipl_win_probability.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.calibration import calibration_curve

FEATURES = ["runs_left", "balls_left", "wickets_left", "crr", "rrr"]


# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
def load_data(matches_path="matches.csv", deliveries_path="deliveries.csv"):
    matches = pd.read_csv(matches_path)
    balls = pd.read_csv(deliveries_path)
    return matches, balls


# ---------------------------------------------------------------
# 2. BUILD THE TABLE (one row per legal ball of the 2nd innings)
# ---------------------------------------------------------------
def build_dataset(matches, balls):
    # Keep only 1st and 2nd innings (ignore super overs)
    balls = balls[balls["inning"].isin([1, 2])].copy()

    # Is this ball a legal delivery? (wides and no-balls do not count as balls faced)
    if "wide_runs" in balls.columns and "noball_runs" in balls.columns:
        balls["legal"] = (balls["wide_runs"] == 0) & (balls["noball_runs"] == 0)
    elif "extras_type" in balls.columns:
        balls["legal"] = ~balls["extras_type"].isin(["wides", "noballs"])
    else:
        balls["legal"] = True

    # Did a wicket fall on this ball?
    if "is_wicket" in balls.columns:
        balls["wicket"] = balls["is_wicket"].astype(int)
    else:
        balls["wicket"] = balls["player_dismissed"].notna().astype(int)

    # Target = 1st innings total + 1
    first = (balls[balls["inning"] == 1]
             .groupby("match_id")["total_runs"].sum()
             .reset_index(name="first_total"))
    first["target"] = first["first_total"] + 1

    # Work on the 2nd innings only
    second = balls[balls["inning"] == 2].copy()
    second = second.merge(first[["match_id", "target"]], on="match_id")

    # Add winner of each match
    winners = matches[["id", "winner"]].rename(columns={"id": "match_id"})
    second = second.merge(winners, on="match_id")
    second = second.dropna(subset=["winner"])          # drop no-result matches

    # Running totals inside each match
    g = second.groupby("match_id")
    second["score"] = g["total_runs"].cumsum()
    second["wickets_fallen"] = g["wicket"].cumsum()
    second["balls_bowled"] = g["legal"].cumsum()

    # Keep only legal balls, and only while the innings is still alive
    second = second[second["legal"]]
    second = second[(second["balls_bowled"] > 0) & (second["balls_bowled"] < 120)]

    # Features
    second["runs_left"] = second["target"] - second["score"]
    second["balls_left"] = 120 - second["balls_bowled"]
    second["wickets_left"] = 10 - second["wickets_fallen"]
    second["crr"] = second["score"] * 6 / second["balls_bowled"]
    second["rrr"] = second["runs_left"] * 6 / second["balls_left"]

    # Label: 1 if the chasing team won, else 0
    second["win"] = (second["batting_team"] == second["winner"]).astype(int)

    # Only keep rows where the match is still undecided on the scoreboard
    second = second[second["runs_left"] > 0]
    second = second.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)

    return second[["match_id", "over", "ball"] + FEATURES + ["win"]].reset_index(drop=True)


# ---------------------------------------------------------------
# 3. TRAIN AND EVALUATE
# ---------------------------------------------------------------
def train_and_evaluate(data):
    X = data[FEATURES]
    y = data["win"]

    # Split BY MATCH (all balls of one match go to the same side)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=data["match_id"]))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Scale features (learn mean/std from TRAIN only)
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(max_iter=1000)
    model.fit(scaler.transform(X_train), y_train)

    # Evaluate
    p_test = model.predict_proba(scaler.transform(X_test))[:, 1]
    print("Accuracy :", round(accuracy_score(y_test, p_test > 0.5), 4))
    print("Log loss :", round(log_loss(y_test, p_test), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, p_test), 4))

    print("\nLearned weights (on scaled features):")
    for name, w in zip(FEATURES, model.coef_[0]):
        print(f"  {name:13s} {w:+.3f}")
    print(f"  {'bias (b)':13s} {model.intercept_[0]:+.3f}")

    # Calibration: when we say 70%, do teams really win ~70% of the time?
    frac_pos, mean_pred = calibration_curve(y_test, p_test, n_bins=10)
    plt.figure(figsize=(5, 5))
    plt.plot(mean_pred, frac_pos, marker="o", label="model")
    plt.plot([0, 1], [0, 1], "--", label="perfect")
    plt.xlabel("Predicted probability")
    plt.ylabel("Actual win fraction")
    plt.title("Calibration curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("calibration.png", dpi=120)
    plt.close()

    return model, scaler, test_idx


# ---------------------------------------------------------------
# 4. PREDICT FOR ANY SITUATION
# ---------------------------------------------------------------
def predict_win(model, scaler, target, score, wickets_fallen, balls_bowled):
    runs_left = target - score
    balls_left = 120 - balls_bowled
    wickets_left = 10 - wickets_fallen
    crr = score * 6 / max(balls_bowled, 1)
    rrr = runs_left * 6 / max(balls_left, 1)
    row = pd.DataFrame([[runs_left, balls_left, wickets_left, crr, rrr]], columns=FEATURES)
    return model.predict_proba(scaler.transform(row))[0, 1]


# ---------------------------------------------------------------
# 5. WIN PROBABILITY GRAPH FOR ONE MATCH
# ---------------------------------------------------------------
def plot_match(model, scaler, data, match_id, filename="win_probability_graph.png"):
    m = data[data["match_id"] == match_id].copy()
    m["p_win"] = model.predict_proba(scaler.transform(m[FEATURES]))[:, 1]
    m["balls_bowled"] = 120 - m["balls_left"]

    plt.figure(figsize=(9, 4))
    plt.plot(m["balls_bowled"] / 6, m["p_win"] * 100)
    plt.axhline(50, color="grey", linestyle="--")
    plt.ylim(0, 100)
    plt.xlabel("Overs")
    plt.ylabel("Chasing team win chance (%)")
    plt.title(f"Win probability - match {match_id}")
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close()
    print(f"Saved {filename}")


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
if __name__ == "__main__":
    matches, balls = load_data()
    data = build_dataset(matches, balls)
    print("Rows:", len(data), "| Matches:", data["match_id"].nunique())
    print("Chasing team win rate:", round(data["win"].mean(), 3), "\n")

    model, scaler, test_idx = train_and_evaluate(data)

    # Example: need 30 runs in 24 balls, 7 wickets in hand
    # target 180, score 150, wickets fallen 3, balls bowled 96
    p = predict_win(model, scaler, target=180, score=150, wickets_fallen=3, balls_bowled=96)
    print(f"\nExample: need 30 from 24 balls, 7 wickets left -> win chance {p*100:.1f}%")

    # Graph for the first match in the test set
    test_match = data.iloc[test_idx]["match_id"].iloc[0]
    plot_match(model, scaler, data, test_match)
