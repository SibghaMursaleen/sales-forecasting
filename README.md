# 📊 Sales Forecasting ML App

This project is a **Sales Forecasting Machine Learning App** built
during my internship at **ElevvoPathways**.\
It uses **XGBoost Regressor** for time-series forecasting to predict
weekly sales for the next 4 weeks.

## 🚀 Features

-   Upload or enter weekly sales data.
-   Data preprocessing with lag features and rolling averages.
-   Train-test split with performance evaluation (MAE, RMSE).
-   Forecast next 4 weeks sales.
-   Interactive **Streamlit UI** for data entry and forecast
    visualization.
-   Downloadable forecast results (CSV) and plotted sales trends.

## 🛠 Tech Stack

-   Python, Pandas, NumPy, Matplotlib
-   XGBoost (ML model)
-   Streamlit (Web UI)

## 📂 Project Structure

-   `app.py` → Streamlit UI for input and visualization.
-   `mycode.py` → ML pipeline (data preprocessing, model training,
    forecasting).
-   `forecast_results.csv` → Generated forecast results.
-   `forecast_plot.png` → Visualization of actual vs predicted vs
    forecasted sales.

## ▶️ Run the App

``` bash
streamlit run app.py
```

## 📈 Sample Forecast Output

-   Predicted 4 weeks of future sales values.
-   Visualization includes training data, test predictions, and future
    forecast.

------------------------------------------------------------------------

👨‍💻 Developed as part of my internship at **ElevvoPathways**.
