# Sales Prediction using Python

Predicting product sales from advertising spend across TV, Radio, and Newspaper using regression and ensemble models.

## Dataset

`Advertising.csv` — 200 records, 4 relevant columns:

| Column | Description |
|---|---|
| TV | Advertising budget spent on TV (in thousands of dollars) |
| Radio | Advertising budget spent on Radio (in thousands of dollars) |
| Newspaper | Advertising budget spent on Newspaper (in thousands of dollars) |
| Sales | Product sales (in thousands of units) |

An extra `Unnamed: 0` index column is dropped during cleaning. The dataset does not include an explicit "target segment" field, so **platform** (TV/Radio/Newspaper) is treated as the segmentation dimension, and a `Dominant_Platform` feature (the channel receiving the largest share of spend for each record) is engineered to represent segment-level behavior.

No missing values or duplicate rows were found.

## Project Structure

```
├── Advertising.csv
├── Sales_Prediction.ipynb
├── README.md
├── sales_prediction_model.pkl   (generated after running the notebook)
├── scaler.pkl                   (generated after running the notebook)
└── selected_features.pkl        (generated after running the notebook)
```

## Workflow (in `Sales_Prediction.ipynb`)

1. **Data Understanding** — shape, dtypes, summary statistics, missing/duplicate checks.
2. **Data Cleaning** — drop redundant index column, remove duplicates, cap outliers using the IQR method.
3. **EDA** — correlation heatmap, scatter/regression plots per channel vs. Sales, distribution histograms.
4. **Feature Engineering**
   - `Total_Spend` — sum of all channel spends
   - `TV_Share`, `Radio_Share`, `Newspaper_Share` — proportion of budget per channel
   - `TV_Radio_Interaction` — captures combined effect of TV and Radio spend
   - `Dominant_Platform` (one-hot encoded) — the channel with the highest spend, acting as a segment indicator
5. **Feature Selection** — features retained if their absolute correlation with `Sales` exceeds 0.1.
6. **Modeling** — Linear Regression, Polynomial Regression (degree 2), and Random Forest Regressor, with 5-fold cross-validation and `GridSearchCV` hyperparameter tuning for the Random Forest.
7. **Evaluation** — R², MAE, RMSE on a held-out test set; actual-vs-predicted plot for the best model.
8. **Impact Analysis**
   - Linear model coefficients and Random Forest feature importances
   - Spend sensitivity simulation (±10–30% change per channel) showing how predicted sales respond
   - Simple ROI proxy (sales generated per unit of spend) for each channel
9. **Forecasting** — a reusable `predict_sales(tv, radio, newspaper)` function plus example budget-reallocation scenarios (increase TV, increase Radio, cut Newspaper, balanced increase).
10. **Model Persistence** — best model, scaler, and selected feature list saved as `.pkl` files via `joblib`.

## Key Findings

- **TV and Radio spend are strongly correlated with Sales**; Newspaper spend has the weakest relationship and lowest feature importance.
- Random Forest outperforms plain Linear Regression on this data, capturing non-linear interaction effects (e.g., TV × Radio).
- Sensitivity simulations show diminishing but consistently positive returns from increasing TV and Radio budgets, while Newspaper spend changes have minimal effect on predicted sales.

## Business Recommendations

1. **Prioritize TV and Radio budgets** — they show the strongest, most consistent relationship with sales.
2. **Reduce Newspaper spend** and reallocate it toward TV/Radio, where the model shows higher sales sensitivity.
3. **Combine TV and Radio campaigns** — the interaction term suggests joint campaigns outperform isolated single-channel spend.
4. **Use the `predict_sales()` function** to simulate sales outcomes before committing to a specific budget split, enabling data-driven marketing budget allocation.

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
jupyter notebook Sales_Prediction.ipynb
```

Run all cells top to bottom. The notebook will generate the trained model file (`sales_prediction_model.pkl`), scaler, and selected feature list in the same directory.
