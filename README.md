# Sri-Lanka-House-Price-Prediction

**Machine Learning-Based House Price Prediction Using Property Features in Sri Lanka**

## Project Overview

This project aims to develop a Machine Learning model to predict house prices in Sri Lanka using property-related features such as district, land size, number of bedrooms, bathrooms, parking spaces, and other house characteristics.

The system will allow users to enter property details and receive an estimated house price in Sri Lankan Rupees (LKR).

## Project Objectives

- Analyze Sri Lankan house price data.
- Perform data preprocessing and exploratory data analysis (EDA).
- Develop and compare multiple Machine Learning regression models.
- Identify the most suitable model using evaluation metrics.
- Build an interactive web application for house price prediction.

## Dataset Information

- **Dataset:** `house_prices_srilanka.csv`
- **Records:** 20,000
- **Features:** 13 input features
- **Target Variable:** `price_lkr`
- **Problem Type:** Regression

## Project Folder Structure

```text
Sri-Lanka-House-Price-Prediction/
│
├── dataset/
│   └── house_prices_srilanka.csv
│
├── notebooks/
│   └── house_price_prediction.ipynb
│
├── models/
│   └── (Saved trained models)
│
├── results/
│   └── (Model evaluation results and visualizations)
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies and Tools

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost / CatBoost
- Streamlit
- Jupyter Notebook / Google Colab
- Git and GitHub

## Machine Learning Models

The following regression algorithms will be explored:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor
- CatBoost Regressor

## Model Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Application

An interactive Streamlit application will allow users to:

- Enter property details.
- Predict estimated house prices.
- View prediction results in LKR.
- Explore model performance and relevant visualizations.

## Project Status

Currently in the initial project setup and dataset analysis stage.