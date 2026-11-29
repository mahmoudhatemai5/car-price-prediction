# Car Price Prediction

A small machine learning project that takes used-car data (brand, year, mileage, engine size, fuel type, transmission, previous owners) and learns to predict the price.

Built with Python, pandas and scikit-learn. The notebook goes through every step and explains it.

## Files

| File | What it is |
| --- | --- |
| `car_price_prediction.ipynb` | The full notebook: data cleaning, exploration, encoding, model, evaluation |
| `cars_data.csv` | The raw dataset: 1,000 rows and 8 columns |

## Data

| Column | Meaning | Range |
| --- | --- | --- |
| `Brand` | Car brand | 8 brands (Toyota, Mercedes, Hyundai, Nissan, BMW, Honda, Mazda, Kia) |
| `Year` | Model year | 2010 to 2023 |
| `Mileage` | Odometer in km | 5,207 to 199,812 |
| `Engine_Size` | Engine size in liters | 1.0 to 4.0 |
| `Fuel_Type` | Fuel type | Petrol, Diesel, Electric, Hybrid |
| `Transmission` | Gearbox | Manual, Automatic |
| `Previous_Owners` | Number of previous owners | 1 to 5 |
| `Price` | The target we predict | 3,000 to 43,994 |

Every column has some missing values (most of all `Previous_Owners`), and 13 rows have no price at all.

## Steps

1. **Load and inspect**: `head`, `info` and `describe` to see the column types and the missing values.
2. **Clean**: convert `Previous_Owners` to a number, check for duplicate rows (there are none), and drop the rows with no price since price is the target.
3. **Split**: 80% train and 20% test with `random_state=42` so the split is reproducible.
4. **Impute missing values**: median for numeric columns and most frequent value for text columns. The imputer is fitted on the training set only, and the test set is only transformed, to avoid leaking information.
5. **Explore with plots**: a pairplot, average price by fuel type and by number of owners, the brand distribution, and mileage against price.
6. **Encode text**: `LabelEncoder` for `Transmission` (only two values) and `OneHotEncoder` for `Brand` and `Fuel_Type` (no order between them).
7. **Scale**: `RobustScaler` for `Mileage` because of its large values and outliers, and `StandardScaler` for `Year`.
8. **Model**: `LinearRegression` as a baseline.
9. **Log-transform the price**: `log1p` on the target for both train and test, because the price has a high skew.
10. **Evaluate**: MAE, MSE, RMSE, R2 and MAPE.

## Results

| Setup | R2 on the test set |
| --- | --- |
| Linear Regression on the raw price | 0.73 |
| After `log1p` on the price | 0.88 |

Metrics of the final model, computed on the log-transformed price:

| Metric | Value |
| --- | --- |
| MAE | 0.169 |
| MSE | 0.052 |
| RMSE | 0.228 |
| R2 | 0.879 |
| MAPE | 1.9% |

The log transform made a clear difference, because the raw price has a skew of about 2.1 caused by a few very expensive cars.

Note: these numbers are on the log price, not in currency units.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook car_price_prediction.ipynb
```

Keep `cars_data.csv` in the same folder as the notebook so the `pd.read_csv('cars_data.csv')` line works.

## Next steps

- Try stronger models such as Random Forest and XGBoost and compare.
- Convert predictions back with `np.expm1` before computing the final metrics.
- Try feature engineering such as car age (2023 - Year) instead of the year itself.
