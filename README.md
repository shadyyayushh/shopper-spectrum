# 🛍️ Shopper Spectrum
### Customer Segmentation and Product Recommendations in E-Commerce

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange.svg)](https://scikit-learn.org/)

## 🚀 Live Dashboard

**[Open Shopper Spectrum Dashboard](ADD_YOUR_DEPLOYED_STREAMLIT_URL_HERE)**

> The live deployment link will be added after deployment.

## 📌 Project Overview

Shopper Spectrum is an end-to-end Machine Learning and Data Analytics project that analyzes e-commerce customer purchasing behavior using RFM analysis, K-Means clustering, and a cosine similarity-based product recommendation system.

The project helps businesses understand customer segments, identify valuable customers, recognize customers at risk of inactivity, and recommend similar products based on purchasing patterns.

## 🎯 Project Objectives

- Analyze customer purchasing behavior using transaction data.
- Segment customers using Recency, Frequency, and Monetary (RFM) analysis.
- Apply K-Means clustering to identify meaningful customer groups.
- Develop a product recommendation system using cosine similarity.
- Generate actionable business insights and recommendations.
- Build an interactive dashboard using Streamlit.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook
- Google Colab

## 📊 Dataset

The project uses the Online Retail dataset containing e-commerce transactions.

| Dataset Metric | Value |
|---|---:|
| Original Records | 541,909 |
| Cleaned Records | 392,692 |
| Unique Customers | 4,338 |
| Unique Products | 3,875 |
| Countries | 37 |

## ⚙️ Methodology

### 1. Data Cleaning and Exploratory Data Analysis

- Handled missing values and duplicate records.
- Removed cancelled transactions and invalid quantities/prices.
- Analyzed revenue, customers, products, and sales trends.
- Generated EDA tables and visualizations.

### 2. Customer Segmentation

RFM analysis was performed using:

- **Recency:** Days since the customer's last purchase.
- **Frequency:** Number of unique invoices.
- **Monetary:** Total customer spending.

K-Means clustering was used to identify four customer segments.

| Customer Segment | Customers | Percentage |
|---|---:|---:|
| High-Value Customers | 713 | 16.44% |
| At-Risk Customers | 1,622 | 37.39% |
| Occasional Customers | 837 | 19.29% |
| Regular Customers | 1,166 | 26.88% |

### 3. Product Recommendation System

A product recommendation system was developed using cosine similarity.

- Constructed a customer-product purchase matrix.
- Calculated product similarity scores.
- Generated the top five similar product recommendations for a selected product.
- Saved the similarity matrix and product catalog for reuse.

### 4. Business Interpretation

Developed actionable strategies for customer retention, loyalty programs, customer re-engagement, and product recommendations.

## 🖥️ Streamlit Dashboard

The interactive dashboard provides:

- Project overview and key metrics.
- Customer segmentation distribution.
- RFM segment profiles.
- Business interpretation and recommendations.
- Product recommendations with cosine similarity scores.

## 📸 Dashboard Screenshots

Click any screenshot to view the full image.

### Project Overview

[![Project Overview](screenshots/Project_Overview.png)](screenshots/Project_Overview.png)

### Customer Segmentation Distribution

[![Customer Segmentation Distribution](screenshots/Customer_Segment_Distribution.png)](screenshots/Customer_Segment_Distribution.png)

### RFM Segment Profiles

[![RFM Segment Profiles](screenshots/RFM_Segment_Profiles.png)](screenshots/RFM_Segment_Profiles.png)

### Business Interpretation

[![Business Interpretation](screenshots/Business_Interpretation.png)](screenshots/Business_Interpretation.png)

### Product Recommendations

[![Product Recommendations](screenshots/Product_Recommendations.png)](screenshots/Product_Recommendations.png)

## 📂 Project Resources

Access the project artifacts directly from the repository.

| Resource | Access |
|---|---|
| Jupyter Notebook | [Open Notebook](Notebook/Shopper_Spectrum_Analysis.ipynb) |
| All Models | [Browse Models](Models/) |
| All Tables | [Browse Tables](Tables/) |
| EDA Tables | [Browse EDA Tables](Tables/EDA/) |
| RFM Tables | [Browse RFM Tables](Tables/RFM/) |
| All Visualizations | [Browse Visualizations](Visualizations/) |
| Dashboard Screenshots | [Browse Dashboard Screenshots](screenshots/) |
| Documentation | [Browse Documentation](Documentation/) |
| Dataset | [Browse Dataset](Dataset/) |

### 🤖 Saved Machine Learning Models

- [K-Means Customer Segmentation Model](Models/kmeans_customer_segmentation.pkl)
- [RFM Standard Scaler](Models/rfm_standard_scaler.pkl)
- [Product Similarity Matrix](Models/product_similarity_matrix_compressed.pkl)
- [Product Catalog](Models/product_catalog.pkl)

## 📁 Project Structure

```text
Shopper_Spectrum/
│
├── App/
│   └── app.py
│
├── Dataset/
│   ├── online_retail.csv
│   └── online_retail_cleaned.csv
│
├── Documentation/
│
├── Models/
│   ├── kmeans_customer_segmentation.pkl
│   ├── rfm_standard_scaler.pkl
│   ├── product_similarity_matrix_compressed.pkl
│   └── product_catalog.pkl
│
├── screenshots/
│   ├── Project_Overview.png
│   ├── Customer_Segment_Distribution.png
│   ├── RFM_Segment_Profiles.png
│   ├── Business_Interpretation.png
│   └── Product_Recommendations.png
│
├── Notebook/
│   └── Shopper_Spectrum_Analysis.ipynb
│
├── Tables/
│   ├── EDA/
│   ├── RFM/
│   └── ...
│
├── Visualizations/
│   ├── EDA/
│   ├── RFM/
│   └── Streamlit_Dashboard/
│
├── requirements.txt
└── README.md
```

## 💻 How to Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/shadyyayushh/Shopper-Spectrum.git
cd Shopper-Spectrum
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit dashboard

```bash
streamlit run App/app.py
```

Open the local URL displayed in the terminal.

## 📈 Key Results

- Processed 392,692 cleaned transaction records.
- Identified 4,338 unique customers.
- Developed four meaningful customer segments.
- Built a product similarity model covering 3,875 products.
- Created an interactive Streamlit dashboard integrating the project results.

## 🏁 Conclusion

Shopper Spectrum demonstrates how machine learning and data analytics can support e-commerce businesses in understanding customer behavior, improving customer retention, and delivering relevant product recommendations.

## 👨‍💻 Author

**Ayush Kushwaha**

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: [@shadyyayushh](https://github.com/shadyyayushh)
