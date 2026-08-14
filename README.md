# Rossmann Store Sales Prediction 📊

A Machine Learning project that predicts daily Rossmann store sales using **XGBoost Regressor** and a **Streamlit web application**.

## 🚀 Project Overview

This project uses historical Rossmann store data to predict daily sales based on store, customer, promotion, holiday, competition, and date-related information.

The trained XGBoost model is integrated into a Streamlit application where users can enter store information and receive a predicted daily sales value.

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* XGBoost
* Joblib
* Streamlit
* Scikit-learn

## ✨ Features

* Store information input
* Customer and sales information
* Promotion and holiday information
* Competition information
* Promo2 information
* Date-based features
* XGBoost sales prediction
* Interactive Streamlit interface

## 📁 Project Structure

```text
rossmann-sales-prediction/
│
├── app.py
├── requirements.txt
├── rossmann_xgboost_model.pkl
├── rossmann_model_features.pkl
└── .gitignore
```

## 🤖 Machine Learning Model

**Algorithm:** XGBoost Regressor

**Target:** Daily Sales

The trained model is saved as:

```text
rossmann_xgboost_model.pkl
```

The feature list required by the model is saved as:

```text
rossmann_model_features.pkl
```

## 💻 Run Locally

Clone the repository:

```bash
git clone https://github.com/shiyalkishan/rossmann-sales-prediction.git
cd rossmann-sales-prediction
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📈 Example Prediction

The application takes store and daily information as input and generates a predicted daily sales value.

Example:

```text
Predicted Daily Sales: €6,346.41
```

## 👨‍💻 Author

**Shiyal Kishan**

GitHub: https://github.com/shiyalkishan
