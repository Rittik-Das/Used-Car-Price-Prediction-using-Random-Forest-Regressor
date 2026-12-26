# Used Car Price Prediction Using Random Forest Regressor
![Project Workflow](project_workflow.png)
## 1. Problem Definition

The Used Car Price Prediction task is a supervised continuous regression problem aimed at accurately estimating the fair market listing price (selling_price) of a pre-owned vehicle in India based on its physical attributes, historical usage, and mechanical specifications.

Because the used car market is fragmented and decentralized, individual sellers and dealerships face high pricing variance, leading to either prolonged listing times from overpricing or direct financial loss from underpricing. The objective is to build an end-to-end predictive machine learning model using the Random Forest Regressor to establish a standardized, data-driven benchmark for vehicle pricing.

## 2. Concepts Used

- **Supervised Continuous Regression:** Modeling the complex non-linear relationship between vehicle specifications and a continuous dependent target variable (selling_price).
- **Ensemble Learning (Random Forest Regressor):** Constructing a multitude of decorrelated decision trees via bootstrap aggregation (bagging) and averaging their outputs to control variance and prevent overfitting.
- **Exploratory Data Analysis (EDA):** Profiling distributions, identifying correlations, and analyzing pricing trends across brands, vehicle ages, engine capacities, and fuel types.
- **Data Preprocessing & Feature Engineering:** Handling missing values, cleaning numeric strings (e.g., stripping units like "kmpl", "cc", "bhp"), encoding high-cardinality categorical variables (brand, model, seller_type, fuel_type, transmission_type), and scaling continuous variables.
- **Model Evaluation Metrics:** Quantifying prediction accuracy using Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and R² Score.
- **Model Explainability & Inference Pipeline:** Extracting tree-based feature importance scores to identify primary pricing drivers and constructing a reusable prediction pipeline for real-time sample car valuation.

## 3. Tech Stack Used

- **Language:** Python
- **Data Manipulation & Analysis:** pandas, numpy
- **Data Visualization:** matplotlib, seaborn
- **Machine Learning Framework:** scikit-learn (RandomForestRegressor, train_test_split, StandardScaler, OneHotEncoder/OrdinalEncoder, mean_squared_error, mean_absolute_error, r2_score)
- **Development Environment:** Jupyter Notebook / Google Colab

## 4. Implementation Workflow

- **Import Necessary Libraries:** Load modules for numerical processing (pandas, numpy), visual analytics (matplotlib, seaborn), modeling (RandomForestRegressor), and evaluation metrics (scikit-learn).

- **Import the Dataset:** Read the used car dataset containing categorical details (car_name, brand, model, seller_type, fuel_type, transmission_type), continuous features (vehicle_age, mileage, engine, max_power, seats), and the target variable (selling_price).

- **Exploratory Data Analysis (EDA):**
  - Inspect data types, summary statistics, missing values, and target variable distribution.
  - Visualize relationships between selling_price and key numerical/categorical predictors (e.g., vehicle_age vs. price decay, brand equity, max_power impact).

- **Data Preprocessing and Feature Engineering:**
  - Clean string-formatted numerical columns (extracting numeric values from text containing units like cc, bhp, or kmpl).
  - Handle missing values across mechanical attributes (mileage, engine, max_power, seats).
  - Apply categorical encoding (e.g., One-Hot Encoding for seller_type, fuel_type, transmission_type and Target/Ordinal Encoding for high-cardinality brand and model fields).
  - Perform train-test splitting and feature scaling where appropriate.

- **Model Development:**
  - Instantiate and train the RandomForestRegressor model on the processed training set.
  - Tune hyperparameters (e.g., n_estimators, max_depth, min_samples_split, min_samples_leaf) to optimize predictive accuracy.
  - Evaluate performance on unseen test data using RMSE, MAE, and R² Score metrics.

- **Model Explainability:**
  - Extract feature importances from the trained Random Forest model to determine top pricing factors (e.g., max_power, vehicle_age, engine).

- **Inference Pipeline: Price Prediction for Sample Cars:**
  - Build a clean, reusable inference function that receives raw vehicle attributes, applies data cleaning and transformation steps, and outputs estimated selling prices for sample used cars.

## 5. Data Description (Feature Information)

- **car_name:** Car's Full name, which includes brand and specific model name.
- **brand:** Brand Name of the particular car.
- **model:** Exact model name of the car of a particular brand.
- **seller_type:** Which Type of seller is selling the used car
- **fuel_type:** Fuel used in the used car, which was put up on sale.
- **transmission_type:** Transmission used in the used car, which was put on sale.
- **vehicle_age:** The count of years since car was bought.
- **mileage:** It is the number of kilometer the car runs per litre.
- **engine:** It is the engine capacity in cc(cubic centimeters)
- **max_power:** Max power it produces in BHP.
- **seats:** Total number of seats in car.
- **selling_price:** The sale price which was put up on website.
