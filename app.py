# ui.py
import streamlit as st
import pandas as pd
import os
from mycode import sales_forecast

st.set_page_config(page_title="Sales Forecasting", layout="centered")

# ---------------- Main Title ----------------
st.title("📊 Sales Forecasting App")
st.markdown("Enter your weekly sales data below and generate a **4-week forecast**.")

# Initialize session state
if "sales_data" not in st.session_state:
    st.session_state.sales_data = pd.DataFrame(columns=["Date", "Weekly_Sales"])

# ---------------- Input Form ----------------
with st.form("sales_form", clear_on_submit=True):
    col1, col2 = st.columns(2)
    with col1:
        date_input = st.date_input("Select Date")
    with col2:
        sales_input = st.number_input("Weekly Sales ($)", min_value=0, step=100)

    submitted = st.form_submit_button("➕ Add Entry")
    if submitted:
        new_row = pd.DataFrame({"Date": [date_input], "Weekly_Sales": [sales_input]})
        st.session_state.sales_data = pd.concat([st.session_state.sales_data, new_row], ignore_index=True)

# ---------------- Data Table ----------------
st.subheader("📋 Entered Sales Data")
st.dataframe(st.session_state.sales_data, use_container_width=True)

# Clear Data Button
if st.button("🗑 Clear All Data"):
    st.session_state.sales_data = pd.DataFrame(columns=["Date", "Weekly_Sales"])
    st.warning("Data cleared!")

# ---------------- Data Check ----------------
required_total_rows = 14  # 10 for training + 4 for testing
current_rows = len(st.session_state.sales_data)

if current_rows < required_total_rows:
    st.warning(f"⚠ You have entered **{current_rows} weeks** of data. "
               f"You need **{required_total_rows - current_rows} more weeks** to run the forecast.")
    can_forecast = False
else:
    st.success(f"✅ You have enough data ({current_rows} weeks). Ready to forecast!")
    can_forecast = True

# ---------------- Forecast Button ----------------
if st.button("📈 Generate Forecast", disabled=not can_forecast):
    temp_file_path = "temp_sales_data.csv"
    st.session_state.sales_data.to_csv(temp_file_path, index=False)

    with st.spinner("Generating forecast..."):
        try:
            forecast_df = sales_forecast(temp_file_path)

            st.success("✅ Forecast generated successfully!")

            st.subheader("🔮 Next 4 Weeks Forecast")
            st.dataframe(forecast_df, use_container_width=True)

            if os.path.exists("forecast_plot.png"):
                st.subheader("📊 Forecast Visualization")
                st.image("forecast_plot.png")

            if os.path.exists("forecast_results.csv"):
                with open("forecast_results.csv", "rb") as file:
                    st.download_button(
                        label="⬇ Download Forecast CSV",
                        data=file,
                        file_name="forecast_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"Error: {str(e)}")

    if os.path.exists(temp_file_path):
        os.remove(temp_file_path)
