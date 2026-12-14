
# ============================================================
# SHOPPER SPECTRUM
# Customer Segmentation and Product Recommendation Dashboard
# ============================================================

import os
import glob
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(
    BASE_DIR, "Dataset", "online_retail_cleaned.csv"
)

ASSIGNMENTS_PATH = os.path.join(
    BASE_DIR, "Tables", "RFM", "customer_rfm_segment_assignments.csv"
)

SUMMARY_PATH = os.path.join(
    BASE_DIR, "Tables", "RFM", "customer_segment_summary.csv"
)

SIMILARITY_PATH = os.path.join(
    BASE_DIR, "Models", "product_similarity_matrix_compressed.pkl"
)

CATALOG_PATH = os.path.join(
    BASE_DIR, "Models", "product_catalog.pkl"
)

# Customer segmentation model paths

KMEANS_PATH = os.path.join(
    BASE_DIR, "Models", "kmeans_customer_segmentation.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "Models", "rfm_standard_scaler.pkl"
)

RFM_VISUALS_PATH = os.path.join(
    BASE_DIR, "Visualizations", "RFM"
)


# ============================================================
# 3. CUSTOM CSS - HIGH CONTRAST THEME
# ============================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #e8edf5 !important;
}

/* Main content area */
[data-testid="stMain"] {
    background-color: #e8edf5 !important;
}

/* Header */
[data-testid="stHeader"] {
    background-color: #e8edf5 !important;
}

/* Main content text */
[data-testid="stMain"] p,
[data-testid="stMain"] span,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] small {
    color: #172033 !important;
}

/* Headings */
h1, h2, h3, h4, h5, h6 {
    color: #101827 !important;
    font-weight: 700 !important;
}

/* Main title */
.main-title {
    color: #101827 !important;
    font-size: 36px;
    font-weight: 800;
}

/* Subtitle */
.subtitle {
    color: #475569 !important;
    font-size: 16px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #101827 !important;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Sidebar navigation labels */
[data-testid="stSidebar"] label {
    color: #ffffff !important;
    font-weight: 600;
}

/* Sidebar divider */
[data-testid="stSidebar"] hr {
    border-color: #334155 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 17px;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.07);
}

/* Metric labels and values */
[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #101827 !important;
}

/* Cards */
.info-card {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-left: 5px solid #2563eb;
    padding: 18px;
    border-radius: 10px;
    margin-bottom: 12px;
    color: #172033 !important;
}

/* Card text */
.info-card p,
.info-card h3,
.info-card strong {
    color: #172033 !important;
}


/* Select boxes and number inputs */
[data-testid="stSelectbox"] label,
[data-testid="stNumberInput"] label,
[data-testid="stSlider"] label {
    color: #172033 !important;
    font-weight: 700 !important;
}

/* RFM number input fields */
div[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
    font-weight: 700 !important;
    border: 2px solid #64748b !important;
    border-radius: 8px !important;
}

/* Number input background and border */
div[data-testid="stNumberInput"] div[data-baseweb="input"] {
    background-color: #ffffff !important;
    border: 1px solid #64748b !important;
    border-radius: 8px !important;
}

/* Input focus */
div[data-testid="stNumberInput"] input:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.2) !important;
}


/* Prediction status and Business Interpretation */
div[data-testid="stAlert"] {
    background-color: #eaf2ff !important;
    border: 1px solid #93b4e8 !important;
    border-radius: 10px !important;
}

/* Alert message text */
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #172033 !important;
    font-weight: 600 !important;
}

/* Alert icons */
div[data-testid="stAlert"] svg {
    color: #1d4ed8 !important;
}


/* Buttons */
.stButton > button {
    background-color: #1d4ed8;
    color: #ffffff !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 9px 18px;
}

.stButton > button:hover {
    background-color: #1e40af;
    color: #ffffff !important;
    border: none;
}

/* Dataframe text */
[data-testid="stDataFrame"] {
    background-color: #ffffff !important;
}

/* Expander */
[data-testid="stExpander"] {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
}

/* Horizontal divider */
hr {
    border-color: #cbd5e1 !important;
}

/* =====================================================
   FIX: PREDICTION SUCCESS AND BUSINESS INTERPRETATION
   ===================================================== */

/* Force all Streamlit alert containers to use a light background */
div[data-testid="stAlert"] {
    background: #eaf2ff !important;
    background-color: #eaf2ff !important;
    border: 1px solid #93b4e8 !important;
    border-radius: 10px !important;
}

/* Override nested alert backgrounds */
div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] [data-testid="stAlertContent"] {
    background: #eaf2ff !important;
    background-color: #eaf2ff !important;
}

/* Make all alert text readable */
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] label,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
    font-weight: 600 !important;
}

/* Make alert icons visible */
div[data-testid="stAlert"] svg {
    color: #1d4ed8 !important;
    fill: #1d4ed8 !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD DATA
# ============================================================

@st.cache_data
def load_dataset():

    if not os.path.exists(DATASET_PATH):
        return None

    df = pd.read_csv(DATASET_PATH)

    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(
            df["InvoiceDate"], errors="coerce"
        )

    if "CustomerID" in df.columns:
        df["CustomerID"] = df["CustomerID"].astype("Int64")

    if "Revenue" not in df.columns:
        if "TotalPrice" in df.columns:
            df["Revenue"] = df["TotalPrice"]
        elif {"Quantity", "UnitPrice"}.issubset(df.columns):
            df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    return df


@st.cache_data
def load_csv(path):

    if os.path.exists(path):
        return pd.read_csv(path)

    return None


@st.cache_resource
def load_recommendation_models():

    similarity = joblib.load(SIMILARITY_PATH)
    catalog = joblib.load(CATALOG_PATH)

    return similarity, catalog

@st.cache_resource
def load_segmentation_models():

    kmeans = joblib.load(KMEANS_PATH)
    scaler = joblib.load(SCALER_PATH)

    return kmeans, scaler


df = load_dataset()
assignments = load_csv(ASSIGNMENTS_PATH)
segment_summary = load_csv(SUMMARY_PATH)
kmeans, scaler = load_segmentation_models()

# ============================================================
# 5. CHECK REQUIRED FILES
# ============================================================

if df is None:

    st.error(
        "Dataset not found. Please check Dataset/online_retail_cleaned.csv"
    )

    st.stop()


if "CustomerID" not in df.columns:

    st.error("CustomerID column is missing from the dataset.")

    st.stop()


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

SEGMENT_NAMES = {
    0: "High-Value Customers",
    1: "At-Risk Customers",
    2: "Occasional Customers",
    3: "Regular Customers"
}


def find_column(dataframe, possible_names):

    if dataframe is None:
        return None

    for name in possible_names:

        if name in dataframe.columns:
            return name

    return None


def prepare_assignments(data):

    if data is None:
        return None

    data = data.copy()

    cluster_col = find_column(
        data,
        ["Cluster", "cluster", "Cluster_Label", "cluster_label"]
    )

    segment_col = find_column(
        data,
        ["Segment", "segment", "Customer_Segment", "customer_segment"]
    )

    if segment_col is None and cluster_col is not None:

        data["Segment"] = pd.to_numeric(
            data[cluster_col], errors="coerce"
        ).map(SEGMENT_NAMES)

    return data


assignments = prepare_assignments(assignments)


def get_revenue_column(data):

    if "Revenue" in data.columns:
        return "Revenue"

    if "TotalPrice" in data.columns:
        return "TotalPrice"

    return None


def display_section_title(title, description=None):

    st.markdown(f"## {title}")

    if description:
        st.markdown(
            f'<p class="subtitle">{description}</p>',
            unsafe_allow_html=True
        )


def display_info_card(title, description):

    st.markdown(
        f"""
        <div class="info-card">
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:15px 0;">
            <h1 style="color:white !important; font-size:28px;">
                🛍️ Shopper Spectrum
            </h1>
            <p style="color:#cbd5e1 !important;">
                E-Commerce Analytics
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select a Page",
        [
            "📊 Project Overview",
            "👥 Customer Segmentation",
            "📈 RFM Segment Profiles",
            "💡 Business Insights",
            "🛍️ Product Recommendations"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        """
        **Project Information**

        - Domain: E-Commerce
        - Technique: RFM Analysis
        - Clustering: K-Means
        - Recommendation: Cosine Similarity

        ---
        **Developed for Labmentix AI/ML Internship**
        """
    )


# ============================================================
# PAGE 1: PROJECT OVERVIEW
# ============================================================

if page == "📊 Project Overview":

    st.markdown(
        '<p class="main-title">Shopper Spectrum</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Customer Segmentation and Product '
        'Recommendation Dashboard</p>',
        unsafe_allow_html=True
    )

    st.divider()

    display_section_title(
        "Project Overview",
        "An e-commerce analytics solution that identifies customer "
        "behaviour patterns and recommends relevant products."
    )

    total_customers = df["CustomerID"].nunique()

    total_transactions = df["InvoiceNo"].nunique()

    total_products = (
        df["Description"].nunique()
        if "Description" in df.columns
        else df["StockCode"].nunique()
    )

    revenue_col = get_revenue_column(df)

    total_revenue = (
        df[revenue_col].sum()
        if revenue_col is not None
        else 0
    )

    # Key metrics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    col3.metric(
        "Total Products",
        f"{total_products:,}"
    )

    col4.metric(
        "Total Revenue",
        f"£{total_revenue:,.2f}"
    )

    st.divider()

    display_section_title("Monthly Revenue Analysis")

    if (
        "InvoiceDate" in df.columns
        and revenue_col is not None
    ):

        monthly = df.dropna(
            subset=["InvoiceDate"]
        ).copy()

        monthly["Month"] = (
            monthly["InvoiceDate"].dt.to_period("M").astype(str)
        )

        monthly_revenue = (
            monthly.groupby("Month")[revenue_col]
            .sum()
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(12, 5))

        sns.lineplot(
            data=monthly_revenue,
            x="Month",
            y=revenue_col,
            marker="o",
            linewidth=2.5,
            ax=ax
        )

        ax.set_title(
            "Monthly Revenue Trend",
            fontsize=15,
            fontweight="bold"
        )

        ax.set_xlabel("Month")
        ax.set_ylabel("Revenue (£)")
        ax.tick_params(axis="x", rotation=45)

        ax.grid(alpha=0.25)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.info("Monthly revenue data is unavailable.")

    st.divider()

    display_section_title("Project Methodology")

    col1, col2 = st.columns(2)

    with col1:

        display_info_card(
            "1. Data Preparation",
            "Cleaned the Online Retail dataset by handling missing "
            "values, duplicates, cancelled transactions and invalid records."
        )

        display_info_card(
            "2. Customer Segmentation",
            "Used Recency, Frequency and Monetary features to understand "
            "customer purchasing behaviour."
        )

    with col2:

        display_info_card(
            "3. K-Means Clustering",
            "Applied K-Means clustering to group customers into "
            "meaningful behavioural segments."
        )

        display_info_card(
            "4. Product Recommendation",
            "Used cosine similarity to recommend products based on "
            "similar customer purchasing patterns."
        )


# ============================================================
# PAGE 2: CUSTOMER SEGMENTATION
# ============================================================

elif page == "👥 Customer Segmentation":

    display_section_title(
        "Customer Segmentation",
        "Explore the four customer groups identified through RFM analysis."
    )

    if assignments is None:

        st.warning(
            "Customer assignments file not found. "
            "Check Tables/RFM/customer_rfm_segment_assignments.csv"
        )

    else:

        segment_col = find_column(
            assignments,
            ["Segment", "segment", "Customer_Segment"]
        )

        customer_col = find_column(
            assignments,
            ["CustomerID", "customer_id"]
        )

        if segment_col is None:

            st.warning(
                "A customer segment column could not be identified "
                "in the assignments file."
            )

        else:

            segment_counts = (
                assignments[segment_col]
                .value_counts()
                .reset_index()
            )

            segment_counts.columns = [
                "Segment",
                "Customer Count"
            ]

            total = segment_counts["Customer Count"].sum()

            segment_counts["Percentage"] = (
                segment_counts["Customer Count"] / total * 100
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Customer Distribution")

                fig, ax = plt.subplots(figsize=(8, 5))

                ax.pie(
                    segment_counts["Customer Count"],
                    labels=segment_counts["Segment"],
                    autopct="%1.1f%%",
                    startangle=90
                )

                ax.set_title("Customer Segment Distribution")

                st.pyplot(fig)

                plt.close(fig)

            with col2:

                st.markdown("### Customer Count by Segment")

                fig, ax = plt.subplots(figsize=(8, 5))

                sns.barplot(
                    data=segment_counts,
                    x="Segment",
                    y="Customer Count",
                    ax=ax
                )

                ax.set_title("Customers in Each Segment")
                ax.set_xlabel("")
                ax.set_ylabel("Number of Customers")
                ax.tick_params(axis="x", rotation=25)

                plt.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

            st.divider()

            display_section_title("Segment Explorer")

            selected_segment = st.selectbox(
                "Choose a Customer Segment",
                segment_counts["Segment"].tolist()
            )

            selected_data = assignments[
                assignments[segment_col] == selected_segment
            ]

            st.metric(
                "Customers in Selected Segment",
                f"{len(selected_data):,}"
            )

            st.dataframe(
                selected_data.head(20),
                use_container_width=True
            )

            st.caption(
                "Showing up to 20 customer records from the selected segment."
            )

            st.divider()

            st.markdown("### Segment Distribution Table")

            st.dataframe(
                segment_counts,
                use_container_width=True,
                hide_index=True
            )


            # ========================================================
            # CUSTOMER SEGMENT PREDICTION
            # ========================================================

            st.divider()

            display_section_title(
                "Predict Customer Segment",
                "Enter RFM values to identify the customer's behaviour segment."
            )

            st.markdown("### Enter Customer RFM Details")

            col1, col2, col3 = st.columns(3)

            with col1:
                recency = st.number_input(
                    "Recency (Days)",
                    min_value=0,
                    value=30,
                    step=1,
                    help="Number of days since the customer's last purchase."
                )

            with col2:
                frequency = st.number_input(
                    "Frequency (Transactions)",
                    min_value=1,
                    value=5,
                    step=1,
                    help="Total number of unique invoices purchased by the customer."
                )

            with col3:
                monetary = st.number_input(
                    "Monetary (£)",
                    min_value=0.0,
                    value=1000.0,
                    step=100.0,
                    help="Total amount spent by the customer."
                )

            if st.button("🔍 Predict Cluster", use_container_width=True):
                try:
                    # Check whether model files exist
                    if (
                        not os.path.exists(KMEANS_PATH)
                        or not os.path.exists(SCALER_PATH)
                    ):
                        st.error(
                            "KMeans model or StandardScaler file is missing."
                        )
                    else:
                        # Load saved models
                        kmeans, scaler = load_segmentation_models()

                        # Prepare RFM input
                        rfm_input = pd.DataFrame(
                            [[recency, frequency, monetary]],
                            columns=[
                                "Recency",
                                "Frequency",
                                "Monetary"
                            ]
                        )

                        # Apply log transformation
                        rfm_log = np.log1p(rfm_input)

                        # Apply saved StandardScaler
                        rfm_scaled = scaler.transform(rfm_log)

                        # Predict customer cluster
                        predicted_cluster = int(
                            kmeans.predict(rfm_scaled)[0]
                        )

                        # Map cluster to customer segment
                        predicted_segment = SEGMENT_NAMES.get(
                            predicted_cluster,
                            "Unknown Segment"
                        )

                        st.success(
                            "Customer segment predicted successfully!"
                        )

                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric(
                                "Predicted Cluster",
                                predicted_cluster
                            )

                        with col2:
                            st.metric(
                                "Customer Segment",
                                predicted_segment
                            )

                        # Business interpretation
                        segment_descriptions = {
                            0: (
                                "This customer belongs to the High-Value group. "
                                "Focus on loyalty rewards, exclusive offers "
                                "and customer retention."
                            ),
                            1: (
                                "This customer belongs to the At-Risk group. "
                                "Consider re-engagement campaigns, reminders "
                                "and targeted discounts."
                            ),
                            2: (
                                "This customer belongs to the Occasional group. "
                                "Encourage repeat purchases through bundles "
                                "and personalized recommendations."
                            ),
                            3: (
                                "This customer belongs to the Regular group. "
                                "Strengthen loyalty through membership benefits "
                                "and personalized offers."
                            )
                        }

                        st.markdown("### Business Interpretation")

                        st.info(
                            segment_descriptions.get(
                                predicted_cluster,
                                "No interpretation available."
                            )
                        )

                except Exception as error:
                    st.error(
                        f"Unable to predict customer segment: {error}"
                    )



# ============================================================
# PAGE 3: RFM SEGMENT PROFILES
# ============================================================

elif page == "📈 RFM Segment Profiles":

    display_section_title(
        "RFM Segment Profiles",
        "Understand customer behaviour using Recency, Frequency and Monetary values."
    )

    if segment_summary is not None:

        st.markdown("### Customer Segment Summary")

        st.dataframe(
            segment_summary,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Segment summary CSV was not found. "
            "The saved RFM visualizations are shown below if available."
        )

    st.divider()

    display_section_title("RFM Visualizations")

    if os.path.exists(RFM_VISUALS_PATH):

        image_files = sorted(
            glob.glob(
                os.path.join(RFM_VISUALS_PATH, "*.png")
            )
        )

        if image_files:

            for i in range(0, len(image_files), 2):

                col1, col2 = st.columns(2)

                with col1:

                    image_path = image_files[i]

                    image_title = os.path.splitext(
                        os.path.basename(image_path)
                    )[0].replace("_", " ")

                    st.markdown(f"### {image_title}")

                    st.image(
                        image_path,
                        use_container_width=True
                    )

                if i + 1 < len(image_files):

                    with col2:

                        image_path = image_files[i + 1]

                        image_title = os.path.splitext(
                            os.path.basename(image_path)
                        )[0].replace("_", " ")

                        st.markdown(f"### {image_title}")

                        st.image(
                            image_path,
                            use_container_width=True
                        )

        else:

            st.info("No PNG visualizations found in Visualizations/RFM.")

    else:

        st.info("RFM visualization folder was not found.")


# ============================================================
# PAGE 4: BUSINESS INSIGHTS
# ============================================================

elif page == "💡 Business Insights":

    display_section_title(
        "Business Insights",
        "Business recommendations based on the customer segmentation results."
    )

    display_info_card(
        "⭐ High-Value Customers",
        "These customers contribute strongly to business revenue. "
        "Use loyalty rewards, exclusive offers and personalized "
        "recommendations to retain them."
    )

    display_info_card(
        "⚠️ At-Risk Customers",
        "These customers have not purchased recently. "
        "Use targeted re-engagement campaigns, discount offers "
        "and personalized reminders."
    )

    display_info_card(
        "🛒 Occasional Customers",
        "These customers purchase less frequently. "
        "Encourage repeat purchases through product bundles, "
        "cross-selling and limited-time offers."
    )

    display_info_card(
        "💎 Regular Customers",
        "These customers show consistent purchasing behaviour. "
        "Use membership benefits, loyalty points and personalized "
        "product suggestions to strengthen retention."
    )

    st.divider()

    display_section_title("Recommended Business Strategies")

    strategies = pd.DataFrame({
        "Customer Segment": [
            "High-Value Customers",
            "At-Risk Customers",
            "Occasional Customers",
            "Regular Customers"
        ],

        "Business Strategy": [
            "VIP rewards and exclusive offers",
            "Win-back campaigns and discounts",
            "Cross-selling and product bundles",
            "Loyalty points and membership benefits"
        ],

        "Business Objective": [
            "Customer retention",
            "Customer reactivation",
            "Increase purchase frequency",
            "Improve customer lifetime value"
        ]
    })

    st.dataframe(
        strategies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    display_section_title("Project Conclusion")

    st.markdown("""
    The Shopper Spectrum project demonstrates how e-commerce
    transaction data can be converted into actionable business insights.

    The RFM-based K-Means model identifies different customer
    behaviour patterns, while the product recommendation system
    helps suggest relevant products using cosine similarity.

    Together, these approaches can support customer retention,
    personalized marketing and improved shopping experiences.
    """)


# ============================================================
# PAGE 5: PRODUCT RECOMMENDATIONS
# ============================================================

elif page == "🛍️ Product Recommendations":

    display_section_title(
        "Product Recommendations",
        "Find similar products using the cosine similarity recommendation model."
    )

    if (
        not os.path.exists(SIMILARITY_PATH)
        or not os.path.exists(CATALOG_PATH)
    ):

        st.error(
            "Recommendation model files are missing. "
            "Please check the Models folder."
        )

    else:

        try:

            similarity, catalog = load_recommendation_models()

            # Get available product names from similarity matrix

            if isinstance(similarity, pd.DataFrame):

                product_names = similarity.index.tolist()

            else:

                if isinstance(catalog, pd.DataFrame):

                    catalog_col = find_column(
                        catalog,
                        ["Description", "Product", "ProductName", "product"]
                    )

                    if catalog_col is not None:
                        product_names = catalog[catalog_col].tolist()
                    else:
                        product_names = catalog.iloc[:, 0].tolist()

                elif isinstance(catalog, pd.Series):

                    product_names = catalog.tolist()

                elif isinstance(catalog, dict):

                    product_names = list(catalog.keys())

                else:

                    product_names = list(catalog)

            product_names = sorted(
                list(dict.fromkeys(
                    str(name).strip()
                    for name in product_names
                    if pd.notna(name) and str(name).strip()
                ))
            )

            if not product_names:

                st.error("No products were found in the product catalog.")

            else:

                st.markdown("### Select a Product")

                selected_product = st.selectbox(
                    "Choose a product to get recommendations",
                    product_names,
                    index=(
                        product_names.index("JUMBO BAG RED RETROSPOT")
                        if "JUMBO BAG RED RETROSPOT" in product_names
                        else 0
                    )
                )

                number_of_recommendations = st.slider(
                    "Number of Recommendations",
                    min_value=1,
                    max_value=10,
                    value=5
                )

                if st.button(
                    "✨ Generate Recommendations",
                    use_container_width=True
                ):

                    if isinstance(similarity, pd.DataFrame):

                        if selected_product not in similarity.index:

                            st.error(
                                "Selected product was not found in "
                                "the similarity matrix."
                            )

                        else:

                            scores = similarity.loc[selected_product]

                            recommendations = (
                                scores.drop(labels=[selected_product])
                                .sort_values(ascending=False)
                                .head(number_of_recommendations)
                            )

                            result = pd.DataFrame({
                                "Recommended Product": recommendations.index,
                                "Similarity Score": recommendations.values
                            })

                            st.success("Recommendations generated successfully!")

                            st.markdown("### Recommended Products")

                            for i, row in result.iterrows():

                                st.markdown(
                                    f"""
                                    <div class="info-card">
                                        <h3>#{len(result.index[result.index <= i])}
                                        {row['Recommended Product']}</h3>
                                        <p>Similarity Score:
                                        <strong>{row['Similarity Score']:.4f}</strong>
                                        </p>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )

                            st.dataframe(
                                result,
                                use_container_width=True,
                                hide_index=True
                            )

                    else:

                        st.error(
                            "The similarity matrix is not in the expected "
                            "DataFrame format. Please check the saved model."
                        )

        except Exception as error:

            st.error(
                f"Unable to load or run the recommendation model: {error}"
            )


# ============================================================
# 8. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:10px;">
        <p style="color:#475569 !important;">
            Shopper Spectrum | Customer Segmentation and Product
            Recommendation System
        </p>
        <p style="color:#64748b !important;">
            Developed as part of the Labmentix AI/ML Internship
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
