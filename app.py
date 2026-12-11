
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from scipy.sparse import hstack

# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="RomanSense",
    page_icon="◈",
    layout="wide"
)

# --------------------------------
# Professional Lavender Styling
# --------------------------------

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background-color: #F5F1FA !important;
    color: #493D59 !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* HEADINGS */

h1 {
    color: #40304F !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #57446D !important;
    font-weight: 700 !important;
}

h4 {
    color: #69557F !important;
}

p {
    color: #655A72;
    line-height: 1.7;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #40304F !important;
    border-right: 1px solid #57446D !important;
}

[data-testid="stSidebar"] * {
    color: #F5F1FA !important;
}

[data-testid="stSidebar"] hr {
    border-color: #75618B !important;
}

/* BRAND LOGO */

.brand-container {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 4px 20px 4px;
}

.brand-icon {
    width: 47px;
    height: 47px;
    min-width: 47px;
    background-color: #EAE2F5 !important;
    color: #40304F !important;
    border-radius: 14px;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 25px;
    font-weight: 900;
    border: 1px solid #CFC1E0;
}

.brand-name {
    color: #FFFFFF !important;
    font-size: 23px;
    font-weight: 800;
}

.brand-subtitle {
    color: #D5C9E5 !important;
    font-size: 11px;
    margin-top: 3px;
}

/* SIDEBAR NAVIGATION LABEL */

[data-testid="stSidebar"] [data-testid="stSelectbox"] label {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* NAVIGATION SELECTBOX BACKGROUND */

[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] {
    background-color: #59466F !important;
    border-radius: 10px !important;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #59466F !important;
    border: 1px solid #B7A5CC !important;
    border-radius: 10px !important;
}

/* NAVIGATION SELECTED VALUE TEXT */

[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] *::before,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] *::after {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

/* SELECTED VALUE */

[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"] {
    background-color: #59466F !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* DROPDOWN ARROW */

[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* DROPDOWN MENU */

[data-baseweb="popover"] {
    background-color: #59466F !important;
}

[data-baseweb="popover"] [role="listbox"] {
    background-color: #59466F !important;
}

[data-baseweb="popover"] [role="option"] {
    background-color: #59466F !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

[data-baseweb="popover"] [role="option"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"] {
    background-color: #75618B !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* SIDEBAR BOTTOM CAPTIONS */

[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    background-color: transparent !important;
    font-size: 12px !important;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    background-color: #59466F !important;
    color: #FFFFFF !important;
    border: 1px solid #75618B !important;
    border-radius: 10px !important;
    min-height: 45px;
    font-weight: 650;
    transition: 0.2s;
}

.stButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #75618B !important;
    color: #FFFFFF !important;
    border-color: #75618B !important;
}

/* TEXT INPUT */

.stTextArea textarea,
.stTextInput input {
    background-color: #F0EBF7 !important;
    color: #40304F !important;
    border: 1.5px solid #B7A5CC !important;
    border-radius: 13px !important;
    font-size: 15px !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #88799A !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    background-color: #FCFAFF !important;
    border: 2px solid #75618B !important;
    box-shadow: 0 0 0 2px #E3D9EF !important;
}

.stTextArea label,
.stTextInput label {
    color: #40304F !important;
    font-weight: 650 !important;
}

/* METRICS */

[data-testid="stMetric"] {
    background-color: #EEE8F6 !important;
    border: 1px solid #D8CDE8 !important;
    border-radius: 14px !important;
    padding: 18px !important;
    box-shadow: 0 3px 12px rgba(64, 48, 79, 0.05);
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #655477 !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #40304F !important;
    font-weight: 800 !important;
}

/* CARDS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FCFAFF !important;
    border: 1px solid #DDD3EA !important;
    border-radius: 15px !important;
}

/* ALL ALERT BOXES */

[data-testid="stAlert"] {
    background: #EAE3F3 !important;
    background-color: #EAE3F3 !important;
    border: 1px solid #CFC1E0 !important;
    border-radius: 12px !important;
    color: #40304F !important;
}

/* ALERT INNER BACKGROUND */

[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    background: #EAE3F3 !important;
    background-color: #EAE3F3 !important;
    color: #40304F !important;
}

/* ALERT TEXT */

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] label,
[data-testid="stAlert"] strong,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {
    color: #40304F !important;
}

/* ALERT ICONS */

[data-testid="stAlert"] svg {
    color: #59466F !important;
    fill: #59466F !important;
    stroke: #59466F !important;
}

/* DATAFRAMES */

[data-testid="stDataFrame"] {
    border: 1px solid #D8CDE8 !important;
    border-radius: 12px !important;
    overflow: hidden;
}

/* CAPTIONS */

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #756987 !important;
}

/* CHARTS */

[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
    background-color: #FCFAFF !important;
    border: 1px solid #D8CDE8 !important;
    border-radius: 14px !important;
    padding: 12px !important;
}

/* DIVIDERS */

hr {
    border-color: #D8CDE8 !important;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #756987 !important;
    padding: 25px 0;
    font-size: 13px;
    border-top: 1px solid #D8CDE8;
    margin-top: 25px;
}

/* LINKS */

a {
    color: #59466F !important;
}

/* TEXT SELECTION */

::selection {
    background-color: #DCD0EC;
    color: #40304F;
}

/* RADIO LABELS */

.stRadio label,
.stRadio label * {
    color: #57446D !important;
}

/* TABLE HEADERS */

[data-testid="stDataFrame"] th {
    background-color: #59466F !important;
    color: #FFFFFF !important;
}

/* INPUT FOCUS */

button:focus,
input:focus,
textarea:focus {
    outline-color: #75618B !important;
}

/* CHECKBOXES */

[data-baseweb="checkbox"] div {
    border-color: #75618B !important;
}

[data-baseweb="checkbox"] input:checked + div {
    background-color: #59466F !important;
    border-color: #59466F !important;
}

/* SPINNER */

[data-testid="stSpinner"] *,
.stSpinner > div {
    color: #59466F !important;
}

/* PROGRESS BAR */

[data-testid="stProgressBar"] > div > div {
    background-color: #75618B !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# Table Colour Functions
# --------------------------------

SENTIMENT_COLORS = {
    "Positive": "#E8E0F2",
    "Negative": "#DCD0EC",
    "Neutral": "#F0EBF7",
    "Unsure": "#E3D9EF"
}


def style_results_table(df):

    def color_rows(row):

        sentiment = row["Sentiment"]

        color = SENTIMENT_COLORS.get(
            sentiment,
            "#F5F1FA"
        )

        return [
            f"background-color: {color}; color: #40304F"
            for _ in row
        ]

    return (
        df.style
        .apply(color_rows, axis=1)
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#59466F"),
                    ("color", "#FFFFFF"),
                    ("font-weight", "bold"),
                    ("padding", "13px"),
                    ("border-bottom", "2px solid #75618B")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "11px"),
                    ("border-bottom", "1px solid #D8CDE8")
                ]
            }
        ])
    )


def style_summary_table(df):

    def color_rows(row):

        sentiment = row["Sentiment"]

        color = SENTIMENT_COLORS.get(
            sentiment,
            "#F5F1FA"
        )

        return [
            f"background-color: {color}; color: #40304F"
            for _ in row
        ]

    return (
        df.style
        .apply(color_rows, axis=1)
        .format({"Percentage": "{:.2f}%"})
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#59466F"),
                    ("color", "#FFFFFF"),
                    ("font-weight", "bold"),
                    ("padding", "13px")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "11px"),
                    ("border-bottom", "1px solid #D8CDE8")
                ]
            }
        ])
    )


def style_negative_table(df):

    return (
        df.style
        .set_properties(**{
            "background-color": "#E8E0F2",
            "color": "#40304F",
            "padding": "11px",
            "border-bottom": "1px solid #D8CDE8"
        })
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#59466F"),
                    ("color", "#FFFFFF"),
                    ("font-weight", "bold"),
                    ("padding", "13px")
                ]
            }
        ])
    )


# --------------------------------
# Load Trained Model
# --------------------------------

@st.cache_resource
def load_model():

    model_path = Path(__file__).parent / "romansense_model.joblib"

    return joblib.load(model_path)


try:

    model_package = load_model()

    word_vectorizer = model_package["word_vectorizer"]
    char_vectorizer = model_package["char_vectorizer"]
    sentiment_model = model_package["model"]
    UNSURE_THRESHOLD = model_package["unsure_threshold"]

except Exception as error:

    st.error(f"Model loading failed: {error}")
    st.stop()


# --------------------------------
# Sidebar Navigation
# --------------------------------

st.sidebar.markdown("""
<div class="brand-container">
    <div class="brand-icon">R</div>
    <div>
        <div class="brand-name">RomanSense</div>
        <div class="brand-subtitle">
            ROMAN URDU SENTIMENT ANALYZER
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

page = st.sidebar.selectbox(
    "NAVIGATION",
    [
        "Home",
        "Analyse Comments",
        "Results",
        "About Model"
    ]
)

st.sidebar.divider()

st.sidebar.caption("RomanSense v1.0")
st.sidebar.caption("Sentiment Analysis Dashboard")


# --------------------------------
# Home Page
# --------------------------------

if page == "Home":

    st.title("RomanSense")

    st.subheader(
        "Roman Urdu Comment Sentiment Analyzer"
    )

    st.markdown(
        """
        Understand your customers better with intelligent
        Roman Urdu sentiment analysis.

        RomanSense helps online sellers understand the
        sentiment of customer comments.
        """
    )

    st.divider()

    st.markdown("### What Can RomanSense Do?")

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.markdown("### Positive Sentiment")

            st.write(
                "Identify happy customers and positive "
                "feedback about your products."
            )

    with col2:

        with st.container(border=True):

            st.markdown("### Negative Sentiment")

            st.write(
                "Discover customer complaints and "
                "negative experiences."
            )

    with col3:

        with st.container(border=True):

            st.markdown("### Neutral Sentiment")

            st.write(
                "Identify comments that express neither "
                "positive nor negative opinions."
            )

    col4, col5, col6 = st.columns(3)

    with col4:

        with st.container(border=True):

            st.markdown("### Unsure Predictions")

            st.write(
                "Flag uncertain predictions for manual review."
            )

    with col5:

        with st.container(border=True):

            st.markdown("### Sentiment Analytics")

            st.write(
                "Generate sentiment summaries and distribution charts."
            )

    with col6:

        with st.container(border=True):

            st.markdown("### Text Analysis")

            st.write(
                "Analyse multiple Roman Urdu comments "
                "directly using the text input box."
            )

    st.divider()

    st.info(
        "Enter your Roman Urdu comments individually, "
        "one comment per line, on the Analyse Comments page."
    )

    st.warning(
        "AI predictions may not always be correct. "
        "Please review important comments manually."
    )

    st.markdown(
        '<div class="footer">'
        'RomanSense | Roman Urdu Sentiment Analyzer'
        '</div>',
        unsafe_allow_html=True
    )


# --------------------------------
# Analyse Comments Page
# --------------------------------

elif page == "Analyse Comments":

    st.title("Analyse Roman Urdu Comments")

    st.write(
        "Enter your customer comments below. "
        "Write one comment per line."
    )

    st.divider()

    st.markdown("### Enter Your Comments")

    comment_text = st.text_area(
        "Write your comments:",
        height=250,
        placeholder=(
            "Bohat achi product hai\n"
            "Delivery bohat late thi\n"
            "Theek hai\n"
            "Product ki quality zabardast hai"
        ),
        key="comment_text"
    )

    st.caption(
        "Enter multiple comments by writing each comment on a new line."
    )

    if st.button(
        "Analyse Comments",
        type="primary",
        use_container_width=True
    ):

        if not comment_text.strip():

            st.error(
                "Please enter at least one comment."
            )

        else:

            input_comments = [
                line.strip()
                for line in comment_text.splitlines()
                if line.strip()
            ]

            try:

                with st.spinner("Analysing comments..."):

                    word_features = word_vectorizer.transform(
                        input_comments
                    )

                    char_features = char_vectorizer.transform(
                        input_comments
                    )

                    combined_features = hstack(
                        [word_features, char_features]
                    ).tocsr()

                    predictions = sentiment_model.predict(
                        combined_features
                    )

                    decision_scores = (
                        sentiment_model.decision_function(
                            combined_features
                        )
                    )

                    sorted_scores = np.sort(
                        decision_scores,
                        axis=1
                    )

                    margins = (
                        sorted_scores[:, -1] -
                        sorted_scores[:, -2]
                    )

                    final_labels = [
                        "Unsure" if margin < UNSURE_THRESHOLD
                        else prediction
                        for prediction, margin in zip(
                            predictions, margins
                        )
                    ]

                    results_df = pd.DataFrame({
                        "Comment": input_comments,
                        "Sentiment": final_labels,
                        "Review Status": [
                            "Manual review required"
                            if label == "Unsure"
                            else "Prediction available"
                            for label in final_labels
                        ]
                    })

                    st.session_state["analysis_results"] = results_df

                st.success(
                    f"Analysis completed for "
                    f"{len(results_df)} comments."
                )

                st.subheader("Analysis Results")

                st.dataframe(
                    style_results_table(results_df),
                    use_container_width=True,
                    hide_index=True
                )

                st.info(
                    "Unsure results require manual review. "
                    "Decision margins are not probability percentages."
                )

            except Exception as error:

                st.error(
                    f"An error occurred during analysis: {error}"
                )


# --------------------------------
# Results Page
# --------------------------------

elif page == "Results":

    st.title("Analysis Results")

    results_df = st.session_state.get(
        "analysis_results"
    )

    if results_df is None or results_df.empty:

        st.info(
            "No results available. Please analyse comments first."
        )

    else:

        total_comments = len(results_df)

        sentiment_counts = (
            results_df["Sentiment"]
            .value_counts()
            .reindex(
                ["Positive", "Negative", "Neutral", "Unsure"],
                fill_value=0
            )
        )

        sentiment_percentages = (
            sentiment_counts / total_comments * 100
        )

        # Overall Summary

        st.subheader("Overall Summary")

        col1, col2, col3, col4, col5 = st.columns(5)

        col1.metric("Total", total_comments)

        col2.metric(
            "Positive",
            int(sentiment_counts["Positive"])
        )

        col3.metric(
            "Negative",
            int(sentiment_counts["Negative"])
        )

        col4.metric(
            "Neutral",
            int(sentiment_counts["Neutral"])
        )

        col5.metric(
            "Unsure",
            int(sentiment_counts["Unsure"])
        )

        st.divider()

        # Sentiment Distribution

        st.subheader("Sentiment Distribution")

        chart_df = pd.DataFrame({
            "Sentiment": sentiment_counts.index,
            "Percentage": sentiment_percentages.values
        })

        st.bar_chart(
            chart_df.set_index("Sentiment"),
            color="#75618B",
            use_container_width=True
        )

        # Sentiment Percentages

        st.subheader("Sentiment Percentages")

        st.dataframe(
            style_summary_table(chart_df),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # Negative Comments

        st.subheader("Negative Comments")

        negative_comments = results_df[
            results_df["Sentiment"] == "Negative"
        ]

        if negative_comments.empty:

            st.success(
                "No comments were classified as Negative."
            )

        else:

            st.dataframe(
                style_negative_table(
                    negative_comments[["Comment", "Sentiment"]]
                ),
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Percentages include all analysed comments, "
            "including Unsure results."
        )


# --------------------------------
# About Model Page
# --------------------------------

elif page == "About Model":

    st.title("About RomanSense Model")

    st.write(
        "RomanSense uses a machine learning pipeline "
        "to classify Roman Urdu comments into sentiment categories."
    )

    st.divider()

    st.subheader("Model Architecture")

    with st.container(border=True):

        st.markdown("#### Word-Level TF-IDF")

        st.write(
            "Uses unigrams and bigrams to extract word-level features."
        )

        st.markdown("#### Character-Level TF-IDF")

        st.write(
            "Uses 3–5 character n-grams to capture character patterns."
        )

        st.markdown("#### Combined Features")

        st.write(
            "Combines word-level and character-level features."
        )

        st.markdown("#### Linear Support Vector Classifier")

        st.write(
            "Uses LinearSVC for sentiment classification."
        )

    st.divider()

    # Test Evaluation

    st.subheader("Test Evaluation")

    metric_col1, metric_col2 = st.columns(2)

    metric_col1.metric(
        "Test Accuracy",
        f"{model_package['test_accuracy'] * 100:.2f}%"
    )

    metric_col2.metric(
        "Test Macro-F1",
        f"{model_package['test_macro_f1'] * 100:.2f}%"
    )

    st.divider()

    # Uncertainty Handling

    st.subheader("Uncertainty Handling")

    st.write(
        f"Decision margin threshold: {UNSURE_THRESHOLD}"
    )

    st.caption(
        "This threshold is based on LinearSVC decision margins, "
        "not calibrated probabilities or confidence percentages."
    )

    st.warning(
        "The model may misclassify comments, especially when "
        "language is ambiguous, sarcastic, or context-dependent. "
        "Manual review is recommended."
    )

    st.divider()

    # Privacy

    st.subheader("Privacy")

    st.write(
        "Comments are processed during the application session. "
        "RomanSense does not intentionally save uploaded comments "
        "to permanent storage."
    )

    st.markdown(
        '<div class="footer">'
        'RomanSense | Machine Learning Project'
        '</div>',
        unsafe_allow_html=True
    )
