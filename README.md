# House Price Prediction

A Streamlit machine-learning project that uses Hyderabad housing data to estimate a property's **monthly rent**. The repository name and project title say “House Price Prediction,” but the included dataset contains rental listings and the app predicts rent—not a property's sale price.

## Project Overview

The app loads Hyderabad housing listings, cleans the area, bedroom, washroom, and rent fields, trains a Linear Regression model, and displays a rent estimate for details entered by the user.

## Project Objectives

- Explore and prepare a real-world housing dataset.
- Train and evaluate a regression model.
- Provide a simple interactive interface for rental estimates.
- Demonstrate a complete introductory machine-learning workflow.

## Features

- Hyderabad dataset preview in the app.
- Input controls for area, bedrooms, and washrooms.
- On-demand monthly rent estimate in Indian rupees (₹).
- Notebook with exploratory analysis, model evaluation, and a sample prediction.
- Dataset path resolved relative to the app file, so launch location does not affect loading.

## Technologies Used

- Python
- Streamlit
- pandas and NumPy
- scikit-learn
- Jupyter Notebook
- Matplotlib and Seaborn (used in the notebook)

## Machine Learning Algorithm

The app uses **Linear Regression** with standardized input features. The three model features are area (square feet), bedroom count, and washroom count. The data is split into training and test sets with a fixed random seed before fitting the scaler and model.

## Dataset Information

`Hyderabad_House_Data.csv` contains 1,171 Hyderabad housing listings and 8 source columns, including bedrooms, washrooms, furnishing, tenants, area, price, and locality. The `Price` field represents monthly rental price (₹). Missing or non-numeric area and washroom values are handled during preprocessing. Bedroom counts are extracted from the source labels; studio listings are represented as one bedroom for model input.

The app trains on area, bedrooms, and washrooms because those are the features exposed in its input form. The other source columns are retained in the dataset and shown in the preview but are not model inputs.

## Project Folder Structure

```text
House_price_prediction/
├── .gitignore
├── app.py
├── Hyderabad_House_Data.csv
├── Practice.ipynb
├── README.md
└── requirements.txt
```

## Installation Instructions

1. Install Python 3.9 or newer.
2. Clone or download this repository and open its project folder.
3. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

4. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

## Required Dependencies

The app uses Streamlit, pandas, and scikit-learn. NumPy, Matplotlib, and Seaborn are also listed for the included analysis notebook.

## How to Run the Project

From the project directory, run:

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open it in a browser, enter the property details, and select **Predict House Rent**.

## Sample Prediction

For example, entering **1,400 sq ft**, **2 bedrooms**, and **2 washrooms** produces an estimated monthly rent of approximately **₹19,557** with the included dataset and current model setup. This is a model estimate, not a market valuation or guaranteed rental quote.

## Future Improvements

- Add model evaluation metrics and explain prediction uncertainty in the app.
- Improve data validation and handle additional source-data inconsistencies.
- Add relevant features such as locality and furnishing to the input form and model.
- Compare Linear Regression with other regression algorithms.
- Use a separate sale-price dataset if sale-price prediction is desired.
