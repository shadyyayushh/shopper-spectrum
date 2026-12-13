
# ============================================================
# SHOPPER SPECTRUM
# Customer Segmentation and Product Recommendation Dashboard
# ============================================================
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide"
)

# ------------------------------------------------------------
# 2. PROJECT PATHS
# ------------------------------------------------------------

# Get the main project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(
    BASE_DIR, "Dataset", "online_retail_cleaned.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "Models")

TABLE_DIR = os.path.join(BASE_DIR, "Tables")

SIMILARITY_PATH = os.path.join(MODEL_DIR, "product_similarity_matrix_compressed.pkl")

CATALOG_PATH = os.path.join(
    MODEL_DIR, "product_catalog.pkl"
)

# ------------------------------------------------------------
# 3. LOAD DATA
# ------------------------------------------------------------

@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)

# ------------------------------------------------------------
# 4. LOAD SAVED MODELS
# ------------------------------------------------------------

@st.cache_resource
def load_recommendation_models():

    similarity_matrix = joblib.load(SIMILARITY_PATH)

    product_catalog = joblib.load(CATALOG_PATH)

    return similarity_matrix, product_catalog

# ------------------------------------------------------------
# 5. LOAD PROJECT DATA AND MODELS
# ------------------------------------------------------------

try:

    df = load_dataset()

    product_similarity, product_catalog = (
        load_recommendation_models()
    )

    st.success("Dataset and recommendation models loaded successfully!")

except Exception as e:

    st.error(f"Error loading project files: {e}")

    st.stop()

# ------------------------------------------------------------
# 6. DASHBOARD HEADER
# ------------------------------------------------------------

st.title("🛍️ Shopper Spectrum")

st.subheader(
    "Customer Segmentation and Product Recommendations "
    "in E-Commerce"
)

st.markdown(
    "An interactive machine learning dashboard for "
    "understanding customer purchasing behavior and "
    "discovering similar products."
)

st.divider()

# ------------------------------------------------------------
# 7. PROJECT OVERVIEW
# ------------------------------------------------------------

st.header("📊 Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Total Transactions",
        value=f"{df['InvoiceNo'].nunique():,}"
    )

with col2:
    st.metric(
        label="Total Customers",
        value=f"{df['CustomerID'].nunique():,}"
    )

with col3:
    st.metric(
        label="Unique Products",
        value=f"{len(product_catalog):,}"
    )

st.divider()

st.info(
    "The dashboard uses RFM analysis, K-Means customer "
    "segmentation, and cosine similarity-based product "
    "recommendations."
)


# ============================================================
# 8. CUSTOMER SEGMENTATION DASHBOARD
# ============================================================

st.divider()

st.header("👥 Customer Segmentation Analysis")

st.markdown(
    "Explore customer groups identified using "
    "Recency, Frequency, and Monetary (RFM) analysis "
    "and K-Means clustering."
)

# ------------------------------------------------------------
# LOAD CUSTOMER SEGMENTATION DATA
# ------------------------------------------------------------

@st.cache_data
def load_customer_data():

    assignments = pd.read_csv(
        os.path.join(
            TABLE_DIR,
            "RFM",
            "customer_rfm_segment_assignments.csv"
        )
    )

    summary = pd.read_csv(
        os.path.join(
            TABLE_DIR,
            "RFM",
            "customer_segment_summary.csv"
        )
    )

    # Remove unnecessary index column
    summary = summary.drop(
        columns=["Unnamed: 0"],
        errors="ignore"
    )

    return assignments, summary


try:

    customer_data, segment_summary = load_customer_data()

    st.success("Customer segmentation data loaded successfully!")

except Exception as e:

    st.error(f"Unable to load customer segmentation data: {e}")
    st.stop()


# ------------------------------------------------------------
# SEGMENT OVERVIEW METRICS
# ------------------------------------------------------------

st.subheader("📊 Customer Segment Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Customers",
        f"{customer_data['CustomerID'].nunique():,}"
    )

with col2:
    st.metric(
        "Number of Segments",
        segment_summary.shape[0]
    )

with col3:
    st.metric(
        "Largest Segment",
        segment_summary.loc[
            segment_summary["Customer_Count"].idxmax(),
            "Customer_Segment"
        ]
    )

with col4:
    st.metric(
        "High-Value Customers",
        f"{segment_summary.loc[segment_summary['Customer_Segment'] == 'High-Value Customers', 'Customer_Count'].sum():,}"
    )


# ------------------------------------------------------------
# CUSTOMER SEGMENT DISTRIBUTION
# ------------------------------------------------------------

st.subheader("Customer Segment Distribution")

chart_data = segment_summary.set_index(
    "Customer_Segment"
)["Customer_Count"]

st.bar_chart(chart_data)

# ------------------------------------------------------------
# CUSTOMER SEGMENT PERCENTAGES
# ------------------------------------------------------------

# Customer Segment Percentage
st.subheader("Customer Segment Percentage")

percentage_data = segment_summary.sort_values(
    "Customer_Percentage", ascending=True
)

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    data=percentage_data,
    x="Customer_Percentage",
    y="Customer_Segment",
    ax=ax
)

ax.set_xlabel("Percentage of Customers (%)")
ax.set_ylabel("Customer Segment")
ax.set_xlim(0, 100)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%", padding=3)

st.pyplot(fig)
plt.close(fig)


# ------------------------------------------------------------
# RFM SEGMENT PROFILE
# ------------------------------------------------------------

st.subheader("📈 RFM Segment Profiles")

display_columns = [
    "Customer_Segment",
    "Customer_Count",
    "Recency_Median",
    "Frequency_Median",
    "Monetary_Median",
    "Customer_Percentage"
]

st.dataframe(
    segment_summary[display_columns].style.format({
        "Recency_Median": "{:.1f}",
        "Frequency_Median": "{:.1f}",
        "Monetary_Median": "£{:,.2f}",
        "Customer_Percentage": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)


# ------------------------------------------------------------
# SELECT AND EXPLORE A CUSTOMER SEGMENT
# ------------------------------------------------------------

st.subheader("🔍 Explore Individual Customer Segments")

selected_segment = st.selectbox(
    "Select a Customer Segment",
    segment_summary["Customer_Segment"].tolist()
)

filtered_customers = customer_data[
    customer_data["Customer_Segment"] == selected_segment
]

selected_summary = segment_summary[
    segment_summary["Customer_Segment"] == selected_segment
].iloc[0]

st.markdown(f"### {selected_segment}")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Customers",
        f"{int(selected_summary['Customer_Count']):,}"
    )

with col2:
    st.metric(
        "Median Frequency",
        f"{selected_summary['Frequency_Median']:.0f}"
    )

with col3:
    st.metric(
        "Median Spending",
        f"£{selected_summary['Monetary_Median']:,.2f}"
    )

st.markdown("**Customer Sample**")

st.dataframe(
    filtered_customers.head(10),
    use_container_width=True,
    hide_index=True
)


# ------------------------------------------------------------
# BUSINESS INTERPRETATION
# ------------------------------------------------------------

business_strategies = {
    "High-Value Customers":
        "Reward these customers with loyalty benefits, "
        "exclusive offers, and premium experiences.",

    "At-Risk Customers":
        "Launch personalized win-back campaigns and "
        "targeted discounts to encourage repeat purchases.",

    "Occasional Customers":
        "Use cross-selling and personalized recommendations "
        "to encourage more frequent purchases.",

    "Regular Customers":
        "Focus on customer retention, loyalty rewards, "
        "and relevant product suggestions."
}

st.info(
    f"💡 Business Strategy: {business_strategies[selected_segment]}"
)


# ============================================================
# PRODUCT RECOMMENDATION SYSTEM
# ============================================================

st.divider()

st.header("🛍️ Product Recommendation System")

st.write(
    "Discover products similar to a selected product "
    "using cosine similarity."
)

# Check whether recommendation models are available
if product_similarity is not None and product_catalog is not None:

    st.success("Product recommendation model loaded successfully!")

    # Product selection
    selected_product = st.selectbox(
        "🔍 Select a Product",
        options=product_catalog,
        index=0
    )

    # Number of recommendations
    num_recommendations = st.slider(
        "Number of Recommendations",
        min_value=1,
        max_value=10,
        value=5
    )

    # Recommendation button
    if st.button("Get Product Recommendations", width="stretch"):

        if selected_product in product_similarity.index:

            # Get similarity scores for selected product
            similarity_scores = product_similarity[selected_product]

            # Sort scores in descending order
            recommendations = similarity_scores.sort_values(
                ascending=False
            )

            # Remove the selected product itself
            recommendations = recommendations[
                recommendations.index != selected_product
            ]

            # Select top N recommendations
            recommendations = recommendations.head(
                num_recommendations
            )

            # Create result DataFrame
            recommendation_df = pd.DataFrame({
                "Recommended Product": recommendations.index,
                "Cosine Similarity Score": recommendations.values
            })

            st.subheader("⭐ Recommended Products")

            st.write(f"Products similar to: **{selected_product}**")

            # Display recommendations
            st.dataframe(
                recommendation_df.style.format({
                    "Cosine Similarity Score": "{:.4f}"
                }),
                width="stretch",
                hide_index=True
            )

            st.success(
                f"Successfully generated {len(recommendation_df)} recommendations!"
            )

        else:
            st.error("Selected product was not found in the similarity matrix.")

else:
    st.error("Product recommendation models are not available.")
