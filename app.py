
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

# Load files
@st.cache_resource
def load_models():
    rating = joblib.load("rating_model.pkl")
    visit = joblib.load("visit_mode_model.pkl")
    return rating, visit

@st.cache_data
def load_data():
    return pd.read_csv("featured_tourism.csv")

rating_model, visit_model = load_models()
df = load_data()

# Application title
st.title("🌍 Tourism Experience Analytics")
st.markdown("### Discover | Predict | Explore")
st.caption("An intelligent tourism analytics and recommendation platform")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a section",
    [
        "Dashboard",
        "Rating Prediction",
        "Visit Mode Prediction",
        "Attraction Recommendations"
    ]
)

# Feature definitions from the trained models
reg_num = [
    "VisitYear", "VisitMonth", "IsLocalVisitor",
    "UserVisitCount", "UserUniqueTypes",
    "AttractionVisitCount", "AttractionRatingStd"
]

reg_cat = [
    "VisitMode", "Continent", "Region", "Country",
    "AttractionType", "Attraction", "VisitSeason",
    "UserDominantVisitMode"
]

clf_num = [
    "VisitYear", "VisitMonth", "Rating", "IsLocalVisitor",
    "UserVisitCount", "UserAvgRating", "UserRatingStd",
    "UserUniqueTypes", "AttractionVisitCount",
    "AttractionAvgRating", "AttractionRatingStd"
]

clf_cat = [
    "Continent", "Region", "Country",
    "AttractionType", "Attraction", "VisitSeason"
]

def prepare_input(numeric, categorical, selections):
    data = {}

    for col in numeric:
        if col in selections:
            data[col] = [selections[col]]
        else:
            data[col] = [float(df[col].median())]

    for col in categorical:
        if col in selections:
            data[col] = [selections[col]]
        else:
            data[col] = ["Unknown"]

    return pd.DataFrame(data)

# DASHBOARD
if page == "Dashboard":

    st.header("📊 Tourism Analytics Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Unique Attractions",
              df["Attraction"].nunique())
    c3.metric("Countries",
              df["Country"].nunique())
    c4.metric("Average Rating",
              f"{df['Rating'].mean():.2f}/5")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Popular Attractions")
        popular = df["Attraction"].value_counts().head(10)
        st.bar_chart(popular)

    with right:
        st.subheader("Visit Mode Distribution")
        st.bar_chart(df["VisitMode"].value_counts())

    st.subheader("Average Rating by Attraction Type")
    ratings = df.groupby("AttractionType")["Rating"].mean()
    st.bar_chart(ratings)

    st.subheader("Tourism Data")
    st.dataframe(df.head(20), use_container_width=True)

# RATING PREDICTION
elif page == "Rating Prediction":

    st.header("⭐ Attraction Rating Prediction")
    st.write("Predict the expected rating of a tourist attraction.")

    options = {}
    categorical_options = [
        "VisitMode", "Continent", "Region", "Country",
        "AttractionType", "Attraction", "VisitSeason",
        "UserDominantVisitMode"
    ]

    for col in categorical_options:
        values = sorted(df[col].dropna().astype(str).unique())
        options[col] = st.selectbox(
            col.replace("_", " "),
            values,
            key="rating_" + col
        )

    with st.expander("Additional visit information"):
        options["VisitYear"] = st.number_input(
            "Visit Year", value=int(df["VisitYear"].median()))
        options["VisitMonth"] = st.slider("Visit Month", 1, 12, 6)
        options["IsLocalVisitor"] = st.selectbox(
            "Local Visitor", [0, 1])
        options["UserVisitCount"] = st.number_input(
            "User Visit Count", min_value=0, value=3)
        options["UserUniqueTypes"] = st.number_input(
            "User Unique Attraction Types", min_value=0, value=2)
        options["AttractionVisitCount"] = st.number_input(
            "Attraction Visit Count", min_value=0, value=10)
        options["AttractionRatingStd"] = float(
            df["AttractionRatingStd"].median())

    if st.button("Predict Attraction Rating"):
        X = prepare_input(reg_num, reg_cat, options)
        prediction = rating_model.predict(X)[0]
        st.success(f"Predicted Rating: {prediction:.2f} / 5")

# VISIT MODE PREDICTION
elif page == "Visit Mode Prediction":

    st.header("👥 Visit Mode Prediction")
    st.write("Predict the likely visit mode using user and attraction details.")

    options = {}

    for col in clf_cat:
        values = sorted(df[col].dropna().astype(str).unique())
        options[col] = st.selectbox(
            col.replace("_", " "),
            values,
            key="visit_" + col
        )

    with st.expander("Additional user details"):
        options["VisitYear"] = st.number_input(
            "Visit Year", value=int(df["VisitYear"].median()))
        options["VisitMonth"] = st.slider(
            "Visit Month", 1, 12, 6, key="visit_month")
        options["Rating"] = st.slider("Expected Rating", 1, 5, 4)
        options["IsLocalVisitor"] = st.selectbox(
            "Is Local Visitor?", [0, 1], key="local")
        options["UserVisitCount"] = st.number_input(
            "User Visit Count", min_value=0, value=3, key="count")
        options["UserAvgRating"] = float(df["UserAvgRating"].median())
        options["UserRatingStd"] = float(df["UserRatingStd"].median())
        options["UserUniqueTypes"] = st.number_input(
            "Unique Types Visited", min_value=0, value=2)
        options["AttractionVisitCount"] = st.number_input(
            "Attraction Visit Count", min_value=0, value=10, key="at_count")
        options["AttractionAvgRating"] = float(
            df["AttractionAvgRating"].median())
        options["AttractionRatingStd"] = float(
            df["AttractionRatingStd"].median())

    if st.button("Predict Visit Mode"):
        X = prepare_input(clf_num, clf_cat, options)
        prediction = visit_model.predict(X)[0]
        st.success(f"Predicted Visit Mode: {prediction}")

# RECOMMENDATIONS
elif page == "Attraction Recommendations":

    st.header("📍 Personalized Attraction Recommendations")
    st.write("Discover attractions based on your preferences.")

    cities = sorted(df["CityName"].dropna().unique())
    types = sorted(df["AttractionType"].dropna().unique())

    city = st.selectbox("Select City", cities)
    attraction_type = st.selectbox(
        "Preferred Attraction Type", ["All"] + types)

    minimum_rating = st.slider(
        "Minimum Average Rating", 1.0, 5.0, 3.0, 0.5)

    if st.button("Find Recommendations"):

        recommendations = df.copy()

        recommendations = recommendations[
            recommendations["CityName"] == city
        ]

        if attraction_type != "All":
            recommendations = recommendations[
                recommendations["AttractionType"] == attraction_type
            ]

        recommendations = recommendations[
            recommendations["Rating"] >= minimum_rating
        ]

        results = recommendations.groupby(
            ["Attraction", "AttractionType", "CityName"]
        ).agg(
            Average_Rating=("Rating", "mean"),
            Visits=("Rating", "count")
        ).reset_index()

        results = results.sort_values(
            ["Average_Rating", "Visits"],
            ascending=False
        ).head(10)

        if results.empty:
            st.warning("No matching attractions found.")
        else:
            st.success("Recommended attractions for you!")
            st.dataframe(
                results.round(2),
                use_container_width=True,
                hide_index=True
            )

st.sidebar.divider()
st.sidebar.caption("Tourism Experience Analytics | ML Project")
