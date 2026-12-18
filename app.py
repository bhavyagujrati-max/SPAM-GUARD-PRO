
import os
import json
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from database import (
    init_db,
    register_user,
    login_user,
    save_prediction,
    get_history,
    get_user_stats,
    delete_history
)

# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")
COMPARISON_PATH = os.path.join(MODEL_DIR, "model_comparison.csv")

st.set_page_config(
    page_title="SpamGuard AI Pro",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

init_db()

# =====================================================
# 2. CUSTOM UI DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #080D1B, #111C32);
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background: #101A2C;
    border-right: 1px solid #263550;
}

[data-testid="stMetric"] {
    background: #17243A;
    padding: 20px;
    border: 1px solid #293D5C;
    border-radius: 14px;
}

.stButton > button {
    background: linear-gradient(90deg, #2563EB, #4F46E5);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    border: 1px solid #60A5FA;
    color: white;
}

h1, h2, h3 {
    color: #93C5FD;
}

div[data-testid="stTextArea"] textarea {
    background-color: #17243A;
    color: white;
    border-radius: 12px;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
}

hr {
    border-color: #293D5C;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    if os.path.getsize(MODEL_PATH) == 0:
        return None

    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


@st.cache_data
def load_metrics():

    if not os.path.exists(METRICS_PATH):
        return {}

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


@st.cache_data
def load_comparison():

    if not os.path.exists(COMPARISON_PATH):
        return pd.DataFrame()

    return pd.read_csv(COMPARISON_PATH)


model = load_model()
metrics = load_metrics()
comparison = load_comparison()

# =====================================================
# 4. SESSION STATE
# =====================================================

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "username" not in st.session_state:
    st.session_state.username = None


# =====================================================
# 5. PREDICTION FUNCTION
# =====================================================

def predict_message(message):

    prediction = int(model.predict([message])[0])

    confidence = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba([message])[0]

        confidence = float(max(probabilities) * 100)

    result = "SPAM" if prediction == 1 else "HAM"

    return result, confidence


# =====================================================
# 6. EXPLAINABLE AI
# =====================================================

def explain_message(message):

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    vector = vectorizer.transform([message])

    feature_names = vectorizer.get_feature_names_out()

    # Linear models
    if hasattr(classifier, "coef_"):

        weights = classifier.coef_[0]

    # Naive Bayes models
    elif hasattr(classifier, "feature_log_prob_"):

        weights = (
            classifier.feature_log_prob_[1]
            - classifier.feature_log_prob_[0]
        )

    else:
        return pd.DataFrame()

    indices = vector.indices
    values = vector.data

    contributions = []

    for index, value in zip(indices, values):

        contribution = float(value * weights[index])

        contributions.append({
            "Word": feature_names[index],
            "Spam Influence": contribution
        })

    explanation = pd.DataFrame(contributions)

    if explanation.empty:
        return explanation

    explanation = explanation.sort_values(
        "Spam Influence",
        ascending=False
    )

    return explanation


# =====================================================
# 7. AUTHENTICATION SCREEN
# =====================================================

if st.session_state.user_id is None:

    st.markdown(
        "<h1 style='text-align:center;'>🛡️ SpamGuard AI Pro</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#94A3B8;'>"
        "Intelligent SMS Security Platform"
        "</p>",
        unsafe_allow_html=True
    )

    left, center, right = st.columns([1, 1.3, 1])

    with center:

        auth_page = st.radio(
            "Account",
            ["Login", "Sign Up"],
            horizontal=True
        )

        if auth_page == "Login":

            st.subheader("Welcome Back")

            username = st.text_input("Username")

            password = st.text_input(
                "Password",
                type="password"
            )

            if st.button("Login"):

                user_id = login_user(username, password)

                if user_id:

                    st.session_state.user_id = user_id
                    st.session_state.username = username

                    st.success("Login successful!")

                    st.rerun()

                else:
                    st.error("Invalid username or password.")

        else:

            st.subheader("Create Your Account")

            username = st.text_input(
                "Choose Username",
                key="signup_username"
            )

            password = st.text_input(
                "Create Password",
                type="password",
                key="signup_password"
            )

            confirm = st.text_input(
                "Confirm Password",
                type="password"
            )

            if st.button("Create Account"):

                if password != confirm:

                    st.error("Passwords do not match.")

                else:

                    success, message = register_user(
                        username,
                        password
                    )

                    if success:
                        st.success(message)
                        st.info("Now log in using your new account.")
                    else:
                        st.error(message)

    st.stop()


# =====================================================
# 8. CHECK MODEL
# =====================================================

if model is None:

    st.error("Machine learning model not found!")

    st.code("py train_model.py")

    st.stop()


# =====================================================
# 9. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("# 🛡️ SpamGuard")

    st.caption("AI MESSAGE SECURITY")

    st.markdown("---")

    st.write(f"Welcome, **{st.session_state.username}**")

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Live Detection",
            "Bulk Detection",
            "Prediction History",
            "About"
        ]
    )

    st.markdown("---")

    st.success("ML Engine Active")

    st.caption(
        f"Model: {metrics.get('best_model', 'Unknown')}"
    )

    if st.button("Logout"):

        st.session_state.user_id = None
        st.session_state.username = None

        st.rerun()


user_id = st.session_state.user_id


# =====================================================
# 10. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("📊 Analytics Dashboard")

    st.caption(
        "Monitor model performance and your SMS detection activity."
    )

    total, spam, ham = get_user_stats(user_id)

    # Metrics from held-out test data
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset Samples",
        metrics.get("dataset_samples", 0)
    )

    c2.metric(
        "Model Accuracy",
        f"{metrics.get('accuracy', 0)*100:.2f}%"
    )

    c3.metric(
        "Messages Analyzed",
        total
    )

    c4.metric(
        "Spam Detected",
        spam
    )

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("Model Performance")

        performance = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
            "Score": [
                metrics.get("accuracy", 0),
                metrics.get("precision", 0),
                metrics.get("recall", 0),
                metrics.get("f1_score", 0)
            ]
        })

        fig = px.bar(
            performance,
            x="Metric",
            y="Score",
            color="Metric",
            text_auto=".3f",
            template="plotly_dark",
            range_y=[0, 1]
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Your Detection Activity")

        if total > 0:

            activity = pd.DataFrame({
                "Category": ["Spam", "Ham"],
                "Count": [spam, ham]
            })

            fig = px.pie(
                activity,
                names="Category",
                values="Count",
                hole=0.55,
                template="plotly_dark",
                color="Category",
                color_discrete_map={
                    "Spam": "#EF4444",
                    "Ham": "#22C55E"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("Analyze messages to generate your activity chart.")

    st.markdown("---")

    st.subheader("Algorithm Comparison")

    if not comparison.empty:

        chart_data = comparison.melt(
            id_vars="Model",
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            chart_data,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            template="plotly_dark",
            range_y=[0, 1.05]
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Test Dataset Confusion Matrix")

    cm = np.array(metrics.get("confusion_matrix", []))

    if cm.shape == (2, 2):

        fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted Ham", "Predicted Spam"],
                y=["Actual Ham", "Actual Spam"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues"
            )
        )

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Predicted",
            yaxis_title="Actual"
        )

        st.plotly_chart(fig, use_container_width=True)


# =====================================================
# 11. LIVE DETECTION
# =====================================================

elif page == "Live Detection":

    st.title("🔍 Live SMS Detection")

    st.write(
        "Enter a message and let the machine learning model analyze it."
    )

    message = st.text_area(
        "SMS Message",
        placeholder="Congratulations! You have won a free iPhone...",
        height=160,
        max_chars=10000
    )

    if st.button("Analyze Message"):

        if message.strip():

            result, confidence = predict_message(message)

            save_prediction(
                user_id,
                message,
                result,
                confidence,
                "Single"
            )

            st.markdown("---")

            if result == "SPAM":

                st.error("🚨 SPAM MESSAGE DETECTED")

            else:

                st.success("✅ GENUINE MESSAGE (HAM)")

            if confidence is not None:

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

            else:

                st.info(
                    "This model does not provide calibrated "
                    "prediction probabilities."
                )

            # EXPLAINABLE AI

            st.markdown("---")

            st.subheader("🧠 Explainable AI")

            st.write(
                "These words contributed to the model's spam "
                "versus ham classification."
            )

            explanation = explain_message(message)

            if not explanation.empty:

                explanation["Influence"] = np.where(
                    explanation["Spam Influence"] > 0,
                    "Spam",
                    "Ham"
                )

                fig = px.bar(
                    explanation,
                    x="Spam Influence",
                    y="Word",
                    color="Influence",
                    orientation="h",
                    template="plotly_dark",
                    color_discrete_map={
                        "Spam": "#EF4444",
                        "Ham": "#22C55E"
                    },
                    title="Word-level Model Contributions"
                )

                fig.update_layout(yaxis={"autorange": "reversed"})

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.dataframe(
                    explanation,
                    use_container_width=True
                )

            else:

                st.info("No explainable features found.")

        else:

            st.warning("Please enter an SMS message.")


# =====================================================
# 12. BULK SMS DETECTION
# =====================================================

elif page == "Bulk Detection":

    st.title("📂 Bulk SMS Detection")

    st.write(
        "Upload a CSV file containing multiple SMS messages."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file:

        try:

            bulk_df = pd.read_csv(uploaded_file)

            if bulk_df.empty:
                st.error("Your CSV file is empty.")
                st.stop()

            st.subheader("Dataset Preview")

            st.dataframe(
                bulk_df.head(),
                use_container_width=True
            )

            text_columns = bulk_df.select_dtypes(
                include=["object", "string"]
            ).columns.tolist()

            if not text_columns:
                st.error("No text column found in CSV.")
                st.stop()

            default_column = (
                "message" if "message" in text_columns
                else text_columns[0]
            )

            selected_column = st.selectbox(
                "Select SMS Message Column",
                text_columns,
                index=text_columns.index(default_column)
            )

            if st.button("Analyze All Messages"):

                messages = bulk_df[selected_column].fillna("").astype(str)

                valid_mask = messages.str.strip().ne("")

                if not valid_mask.any():

                    st.warning("No valid messages found.")

                else:

                    valid_messages = messages[valid_mask].tolist()

                    predictions = model.predict(valid_messages)

                    result_df = bulk_df.loc[valid_mask].copy()

                    result_df["Prediction"] = [
                        "SPAM" if p == 1 else "HAM"
                        for p in predictions
                    ]

                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(
                            valid_messages
                        )

                        result_df["Confidence"] = (
                            probabilities.max(axis=1) * 100
                        ).round(2)

                    else:

                        result_df["Confidence"] = np.nan

                    # Save to database
                    for msg, pred, conf in zip(
                        valid_messages,
                        result_df["Prediction"],
                        result_df["Confidence"]
                    ):

                        save_prediction(
                            user_id,
                            msg,
                            pred,
                            None if pd.isna(conf) else float(conf),
                            "Bulk"
                        )

                    st.success(
                        f"Successfully analyzed {len(result_df)} messages!"
                    )

                    spam_count = (
                        result_df["Prediction"] == "SPAM"
                    ).sum()

                    ham_count = (
                        result_df["Prediction"] == "HAM"
                    ).sum()

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total", len(result_df))
                    c2.metric("Spam", int(spam_count))
                    c3.metric("Ham", int(ham_count))

                    st.subheader("Detection Results")

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    fig = px.pie(
                        names=["Spam", "Ham"],
                        values=[spam_count, ham_count],
                        hole=0.5,
                        template="plotly_dark"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    csv_data = result_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Detection Report",
                        data=csv_data,
                        file_name="spamguard_report.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(f"Unable to process CSV: {error}")


# =====================================================
# 13. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.title("🕒 Prediction History")

    rows = get_history(user_id)

    if rows:

        history_df = pd.DataFrame(
            rows,
            columns=[
                "ID",
                "Message",
                "Prediction",
                "Confidence",
                "Source",
                "Date"
            ]
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.download_button(
            "Download My History",
            history_df.to_csv(index=False).encode("utf-8"),
            "my_spamguard_history.csv",
            "text/csv"
        )

        if st.button("Delete My Prediction History"):

            delete_history(user_id)

            st.success("Your prediction history has been cleared.")

            st.rerun()

    else:

        st.info("No prediction history available yet.")


# =====================================================
# 14. ABOUT PAGE
# =====================================================

elif page == "About":

    st.title("About SpamGuard AI Pro")

    st.markdown("""
    ### Project Overview

    SpamGuard AI Pro is a machine learning based
    SMS classification platform.

    ### Technologies

    - Python
    - Streamlit
    - Scikit-learn
    - TF-IDF
    - SQLite
    - Plotly
    - Joblib

    ### Machine Learning Algorithms

    - Multinomial Naive Bayes
    - Complement Naive Bayes
    - Logistic Regression
    - Linear Support Vector Machine

    ### Core Features

    - User authentication
    - Real-time SMS classification
    - Bulk CSV analysis
    - Explainable AI
    - Performance analytics
    - Prediction history
    - Model comparison
    """)

    st.success("SpamGuard AI Pro is ready!")
    st.caption("AI-powered SMS classification platform")
