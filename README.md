# 🛍️ Shopper Spectrum
### Customer Segmentation and Product Recommendations in E-Commerce

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange.svg)](https://scikit-learn.org/)

## 🚀 Live Dashboard

**[Open Shopper Spectrum Dashboard](https://shopper-spectrum-yayush.streamlit.app/)**

## 📌 Project Overview

Shopper Spectrum is an end-to-end e-commerce analytics and machine learning project. It analyzes customer purchasing behaviour using Recency, Frequency and Monetary (RFM) analysis, applies K-Means clustering to identify customer segments, and provides product recommendations using item-based collaborative filtering with cosine similarity.

The project is designed to help businesses understand purchasing patterns, identify valuable and at-risk customers, and discover products with similar customer-purchase patterns.

## 🎯 Project Objectives

- Explore and preprocess an online retail transaction dataset.
- Perform exploratory data analysis (EDA) to understand sales and customer behaviour.
- Calculate customer-level Recency, Frequency and Monetary values.
- Apply K-Means clustering to group customers into interpretable segments.
- Build an item-based product recommendation system using cosine similarity.
- Present the analysis and model outputs through an interactive Streamlit dashboard.

## 🛠️ Technologies Used

- **Language:** Python
- **Data processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine learning:** Scikit-learn
- **Model persistence:** Joblib
- **Dashboard:** Streamlit
- **Notebook environment:** Jupyter Notebook, Google Colab

## 📊 Dataset and Data Preparation

The project uses the Online Retail transaction dataset.

| Dataset Metric | Value |
|---|---:|
| Original records | 541,909 |
| Cleaned records | 392,692 |
| Unique customers | 4,338 |
| Unique products | 3,875 |
| Countries represented | 37 |

Preprocessing included:
- Removing records without a CustomerID.
- Excluding cancelled invoices.
- Removing records with non-positive quantities or unit prices.
- Removing duplicate records.
- Creating transaction revenue for analysis.

The cleaned dataset used by the application is stored at `Dataset/online_retail_cleaned.csv`.

## ⚙️ Methodology

### 1. Exploratory Data Analysis

The notebook examines transaction volume, country-level activity, popular products, sales trends, revenue distributions and customer purchasing behaviour. Supporting tables and visualizations are saved in the project folders.

### 2. RFM Feature Engineering

Each customer is represented using three behavioural measures:

- **Recency:** Number of days since the customer's most recent purchase.
- **Frequency:** Number of unique invoices associated with the customer.
- **Monetary:** Total amount spent by the customer.

The reference date used for RFM calculation is **10 December 2023**. The skewed RFM features were log-transformed using `log1p` and standardized before clustering.

### 3. Customer Segmentation

K-Means models were evaluated across multiple cluster counts using clustering metrics, including the Silhouette Score. A two-cluster configuration produced the highest tested silhouette score (approximately **0.4328**); however, a four-cluster solution was selected for more useful business interpretation.

| Customer Segment | Customers | Percentage |
|---|---:|---:|
| High-Value Customers | 713 | 16.44% |
| At-Risk Customers | 1,622 | 37.39% |
| Occasional Customers | 837 | 19.29% |
| Regular Customers | 1,166 | 26.88% |
| **Total** | **4,338** | **100%** |

The four segments are interpreted as follows:

- **High-Value Customers:** Recent, frequent purchasers with high spending.
- **At-Risk Customers:** Customers whose last purchase was relatively long ago and whose purchase activity is low.
- **Occasional Customers:** Customers with relatively infrequent purchases and lower overall spending.
- **Regular Customers:** Customers showing comparatively consistent purchasing activity.

### 4. Product Recommendation System

An item-based collaborative filtering approach was implemented:

1. Construct a customer-product interaction matrix using purchase quantities.
2. Calculate cosine similarity between product purchase-pattern vectors.
3. Retrieve the most similar products for a selected product.
4. Display the top recommendations and similarity scores in the dashboard.

The similarity score represents similarity in customer purchasing patterns. It does not necessarily mean that two products were purchased together in the same transaction.

### 5. Business Interpretation

The analysis supports strategies such as loyalty rewards for high-value customers, re-engagement campaigns for at-risk customers, cross-selling for occasional customers and retention programmes for regular customers.

## 🖥️ Streamlit Dashboard

The deployed dashboard contains five sections:

- **Project Overview:** Project metrics and monthly revenue trend.
- **Customer Segmentation:** Segment distribution, customer counts and segment exploration.
- **RFM Segment Profiles:** Segment summary and saved RFM visualizations.
- **Business Insights:** Segment-specific business strategies.
- **Product Recommendations:** Product selection and cosine-similarity recommendations.

## 📸 Dashboard Screenshots

### Project Overview
![Project Overview](screenshots/Project_Overview.png)

### Customer Segmentation Distribution
![Customer Segmentation Distribution](screenshots/Customer_Segment_Distribution.png)

### Customer Segment Prediction
![Customer Segment Prediction](screenshots/Customer_Segment_Prediction.png)

### RFM Segment Profiles
![RFM Segment Profiles](screenshots/RFM_Segment_Profiles.png)

### Business Interpretation
![Business Interpretation](screenshots/Business_Interpretation.png)

### Product Recommendations
![Product Recommendations](screenshots/Product_Recommendations.png)

## 🤖 Saved Models and Artifacts

- `Models/kmeans_customer_segmentation.pkl` — fitted K-Means customer segmentation model.
- `Models/rfm_standard_scaler.pkl` — fitted scaler for RFM features.
- `Models/product_similarity_matrix_compressed.pkl` — compressed product similarity matrix used by the dashboard.
- `Models/product_catalog.pkl` — product catalog used by the recommendation module.

The notebook, analysis tables, visualizations and dashboard screenshots are also included in the repository.

## 📁 Project Structure

```text
Shopper_Spectrum/
│
├── App/
│   └── app.py
│
├── Dataset/
│   └── online_retail_cleaned.csv
│
├── Documentation/
│   └── Shopper_Spectrum_Final_Report_Ayush_Kushwaha.pdf
│
├── Models/
│   ├── kmeans_customer_segmentation.pkl
│   ├── rfm_standard_scaler.pkl
│   ├── product_similarity_matrix_compressed.pkl
│   └── product_catalog.pkl
│
├── Notebook/
│   └── Shopper_Spectrum_Analysis.ipynb
│
├── screenshots/
│   ├── Project_Overview.png
│   ├── Customer_Segment_Distribution.png
│   ├── Customer_Segment_Prediction.png
│   ├── RFM_Segment_Profiles.png
│   ├── Business_Interpretation.png
│   └── Product_Recommendations.png
│
├── Tables/
│   ├── EDA/
│   └── RFM/
│
├── Visualizations/
│   ├── EDA/
│   └── RFM/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 💻 Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/shadyyayushh/shopper-spectrum.git
cd shopper-spectrum
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
streamlit run App/app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

## 📈 Key Results

- Cleaned **392,692** transaction records.
- Identified **4,338** unique customers.
- Created four interpretable customer segments.
- Built a product similarity model covering **3,875** products.
- Deployed an interactive Streamlit dashboard.

## ⚠️ Notes and Limitations

- The four-cluster solution was selected for business interpretability, although the tested two-cluster solution achieved a higher silhouette score.
- Product recommendations are based on similarity in customer purchase patterns; they should not be interpreted as proof of causal preference or same-basket co-purchase.
- The dashboard uses precomputed model artifacts saved with the project.

## 🏁 Conclusion

Shopper Spectrum demonstrates how transaction data can be transformed into customer-level behavioural insights and product recommendations. RFM analysis and K-Means clustering provide an interpretable view of customer groups, while item-based cosine similarity supports product discovery. The Streamlit dashboard brings these outputs together in an accessible interface.

## 👨‍💻 Author

**Ayush Kushwaha**  
B.Tech — Computer Science and Engineering (AI & ML)  
GitHub: [@shadyyayushh](https://github.com/shadyyayushh)

## 🔗 Project Links

- **Live Dashboard:** https://shopper-spectrum-yayush.streamlit.app/
- **GitHub Repository:** https://github.com/shadyyayushh/shopper-spectrum


## 📄 Project Report

The complete project documentation is available here:

[Download Shopper Spectrum Final Report](Documentation/Shopper_Spectrum_Final_Report_Ayush_Kushwaha.pdf)

