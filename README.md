# Wine Quality Classification

This project focuses on the binary classification of wine quality based on its physicochemical properties using the **`WineQT.csv`** dataset. The complete workflow—from exploratory data analysis (EDA) and data preprocessing to training and comparing multiple machine learning models and evaluating their performance—is implemented in a single Jupyter notebook. The project also includes a **Streamlit web application** for interactive model testing.

---

## Dataset Description

The project uses the **`WineQT.csv`** dataset containing physicochemical measurements for wine samples.

* **Number of samples:** 1,143
* **Number of input features:** 11 numerical columns (the `Id` column is dropped before training as it carries no predictive value)
* **Input features:**
  * `fixed acidity`
  * `volatile acidity`
  * `citric acid`
  * `residual sugar`
  * `chlorides`
  * `free sulfur dioxide`
  * `total sulfur dioxide`
  * `density`
  * `pH`
  * `sulphates`
  * `alcohol`
* **Target variable (`quality` -> `quality_binary`):**
  * The original quality score ranges from `3` to `8`.
  * For classification purposes, a binary target variable was created:
    * **`0` (lower quality wine):** quality score `< 6` (**522 samples**)
    * **`1` (good quality wine):** quality score `>= 6` (**621 samples**)

---

## Workflow & Pipeline

1. **Data Loading and Initial Inspection**
   * Reviewing the dataset structure (`head()`, `info()`, `describe()`), checking data types (11 `float64` and 2 `int64` columns), and verifying missing values (no null values found).
   * Dropping the `Id` column and creating the binary target column `quality_binary`.

2. **Exploratory Data Analysis (EDA)**
   * Visualizing the distribution of original wine quality ratings using a bar chart (absolute frequency) and a pie chart (percentage class distribution).
   * Visually analyzing the relationships and distributions of the input physicochemical features using `matplotlib` and `seaborn`.

3. **Data Preprocessing Pipeline**
   * Splitting the data into training and testing sets using `train_test_split` with a fixed `RANDOM_STATE = 42` for reproducibility.
   * Building a `scikit-learn` **`Pipeline`** and **`ColumnTransformer`** including:
     * `SimpleImputer` (for robust handling of potential missing values)
     * `StandardScaler` (for standardizing numerical features)

4. **Model Training and Comparison**
   The following classification algorithms were implemented and compared in the notebook:
   * **Logistic Regression** (baseline linear model)
   * **Random Forest Classifier** (tree-based ensemble method)
   * **XGBoost** (`xgboost`)
   * **LightGBM** (`lightgbm`)
   
   **`StratifiedKFold`** (to preserve class proportions in each fold) and **`GridSearchCV`** were used for hyperparameter optimization and reliable cross-validation.

5. **Model Evaluation**
   Model performance was evaluated using standard binary classification metrics:
   * **Accuracy**
   * **F1-score**
   * **ROC-AUC** score and **ROC curves**
   * **Confusion Matrix** and **Classification Report** (`precision`, `recall`, `f1-score` per class)

6. **Model Persistence & Metadata**
   * Using `joblib`, `os`, `json`, and `datetime`, the best-performing trained model/pipeline and its metadata are saved to disk so they can be loaded directly into the testing application.

---

## Streamlit Web Application

Alongside the notebook, a **Streamlit web application** is connected to the saved model to provide simple and interactive testing:
* Input wine physicochemical parameters (acidity, sugar, chlorides, sulphates, pH, density, alcohol, etc.) through an interactive interface.
* Run real-time predictions via the trained model and display whether the wine is classified as **good (`1`)** or **lower quality (`0`)**.

### Running the Application
```bash
pip install streamlit scikit-learn xgboost lightgbm pandas numpy matplotlib seaborn joblib
streamlit run app.py
```
*(Replace `app.py` with the actual filename of your Streamlit script if different.)*

---

## Technologies & Libraries

* **Python** (Jupyter Notebook)
* **Data Processing & Analysis:** `numpy`, `pandas`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`, `xgboost`, `lightgbm`
* **Model Serialization:** `joblib`, `json`
* **Web Interface:** `streamlit`