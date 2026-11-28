# ACDC Member Explorer

This folder contains everything needed to run the dashboard locally:

- `app.py` — the dashboard and its data-cleaning logic
- `data/acdc_dataset.csv` — the input dataset used by the dashboard
- `requirements.txt` — the Python package dependencies

Keep the `data` folder next to `app.py`.

## Run locally

1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open a terminal in the extracted folder and run:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

4. Open the local URL printed by Streamlit in a browser. By default, it is
   `http://localhost:8501`.

The dataset is read from `data/acdc_dataset.csv` using a semicolon delimiter.
The dashboard removes exact duplicate rows, standardizes the configured
country, gender, industry, plan-tier, and boolean values, and preserves numeric
source values for analysis. Chart colors use the eight-color Viridis palette
specified in the Group44 EDA notebook. Categorical values use distinct colors;
boolean `True` uses the green palette color and `False` uses the blue palette
color.
