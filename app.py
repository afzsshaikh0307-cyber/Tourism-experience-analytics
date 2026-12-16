
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("featured_tourism.csv")

df = load_data()
st.write("Available columns:", df.columns.tolist())

st.title("🌍 Tourism Experience Analytics")
st.write(
    "Explore tourism destinations and discover attractions "
    "based on your preferences."
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    ["Home", "Explore Tourism Data", "Find Attractions"]
)

if page == "Home":
    st.header("Welcome to Tourism Experience Analytics")

    st.write(
        "This application helps users explore tourism information, "
        "discover attractions, and find destinations based on their "
        "interests."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Countries", df["Country"].nunique())
    c3.metric("Attractions", df["Attraction"].nunique())

    st.subheader("About the Application")
    st.write(
        "Users can explore tourism records, search destinations, "
        "and discover attractions using interactive filters."
    )

elif page == "Explore Tourism Data":
    st.header("Explore Tourism Data")

    search = st.text_input("Search for an attraction")

    filtered = df.copy()

    if search:
        filtered = filtered[
            filtered["Attraction"].astype(str).str.contains(
                search, case=False, na=False
            )
        ]

    st.write(f"Records found: {len(filtered):,}")
    st.dataframe(filtered.head(500), use_container_width=True)

    st.download_button(
        "Download Tourism Data",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="tourism_data.csv",
        mime="text/csv"
    )


elif page == "Find Attractions":

    st.header("📍 Find Attractions")
    st.write("Discover attractions based on your preferences.")

    cities = sorted(
        df["AttractionCity"].dropna().astype(str).unique().tolist()
    )

    attraction_types = sorted(
        df["AttractionType"].dropna().astype(str).unique().tolist()
    )

    if not cities:
        st.warning("No city information is available in the dataset.")

    else:
        city = st.selectbox("Select City", cities)

        attraction_type = st.selectbox(
            "Select Attraction Type",
            ["All"] + attraction_types
        )

        minimum_rating = st.slider(
            "Minimum Rating", 1.0, 5.0, 3.0, 0.5
        )

        if st.button("Find Attractions"):

            results = df[
                df["AttractionCity"].astype(str) == city
            ].copy()

            if attraction_type != "All":
                results = results[
                    results["AttractionType"].astype(str) == attraction_type
                ]

            results = results[
                results["Rating"] >= minimum_rating
            ]

            recommendations = results.groupby(
                ["Attraction", "AttractionType", "AttractionCity"]
            ).agg(
                Average_Rating=("Rating", "mean"),
                Total_Visits=("Rating", "count")
            ).reset_index()

            recommendations = recommendations.sort_values(
                ["Average_Rating", "Total_Visits"],
                ascending=False
            ).head(10)

            if recommendations.empty:
                st.warning("No matching attractions found.")
            else:
                st.success("Attractions found!")

                st.dataframe(
                    recommendations.round(2),
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download Recommendations",
                    data=recommendations.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="attraction_recommendations.csv",
                    mime="text/csv"
                )

