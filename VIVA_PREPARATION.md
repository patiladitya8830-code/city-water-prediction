# Viva Preparation — City Water Usage Prediction System

## 1. Project introduction (sample answer)

"My project is City Water Usage Prediction System. It is a machine-learning-based decision-support prototype that predicts daily water consumption for different city areas. It uses population, temperature, rainfall, humidity, date and seasonal information. I developed the complete workflow using Python, Pandas, Scikit-learn and Streamlit. The dataset is synthetic, so the project demonstrates the methodology rather than claiming real municipal forecasting accuracy."

## 2. Problem and objective
- Water demand changes with population, weather and season.
- The objective is to estimate daily area-level demand in MLD.
- Better estimates can support planning of treatment, storage and distribution.

## 3. Why regression?
The target, water consumption, is a continuous numeric quantity. Regression algorithms are therefore appropriate.

## 4. Why compare four algorithms?
- Linear Regression: interpretable baseline.
- Decision Tree: captures nonlinear rules.
- Random Forest: averages many trees to reduce variance.
- Gradient Boosting: builds trees sequentially to correct earlier errors.

## 5. Why chronological split?
Future observations must not influence training when evaluating a forecasting-style problem. We train on earlier dates and test on later dates to better represent future prediction.

## 6. Explain preprocessing
Date is converted into calendar features. Numeric missing values are median-imputed and standardized. Categorical area and season values are most-frequent-imputed and one-hot encoded. These transformations are inside a Pipeline, so they are fitted only on training data and reused identically for prediction.

## 7. Explain metrics
- MAE: average absolute error; easy to interpret in MLD.
- MSE: average squared error; gives larger errors more weight.
- RMSE: square root of MSE, in the target unit.
- R²: compares model performance with predicting the test-set mean; can be negative.

## 8. Why Joblib?
Joblib serializes the complete fitted Scikit-learn pipeline. The application loads the saved object and calls `predict`, avoiding separate, potentially inconsistent preprocessing code.

## 9. What is MLD?
MLD means million litres per day. For example, 12 MLD means 12 million litres consumed per day.

## 10. Limitations
The data is synthetic, model performance is not evidence of real-world accuracy, and the prototype does not include all operational factors. Real deployment requires validated utility data, rolling backtests, uncertainty estimates and expert review.

## 11. Likely viva questions
1. What is the target variable?
2. Why is this a regression problem?
3. What is data leakage?
4. Why is a random split inappropriate here?
5. What is one-hot encoding?
6. Why do we impute missing values?
7. What is the difference between MAE and RMSE?
8. What does a negative R² mean?
9. Why did you use a Pipeline?
10. What does Joblib save?
11. How would you improve the project with real data?
12. Why should synthetic data not be used for actual city planning?

## 12. Suggested live demonstration
1. Show the dataset and clearly disclose that it is synthetic.
2. Run `python eda.py` and open two EDA charts.
3. Run `python train_model.py` and explain the chronological split and metrics.
4. Open the Streamlit dashboard.
5. Enter an area and weather conditions on the Prediction page.
6. Show the Model Performance page and explain MAE, RMSE and R².
