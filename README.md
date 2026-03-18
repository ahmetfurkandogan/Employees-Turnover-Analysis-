# Employee Turnover Prediction (Machine Learning Project)

## Project Overview

This project aims to predict employee turnover using machine learning techniques. The goal is to help HR departments identify employees at risk of leaving and take proactive retention measures.

---

## Dataset

* Source: Kaggle HR Analytics Dataset
* Features include:

  * Satisfaction level
  * Last evaluation score
  * Number of projects
  * Monthly working hours
  * Time spent in company
  * Promotion history
  * Department
  * Salary

---

##  Project Workflow

### 1. Data Preprocessing

* Checked for missing values
* Converted categorical variables using One-Hot Encoding

### 2. Exploratory Data Analysis (EDA)

* Correlation heatmap
* Distribution analysis
* Employee behavior insights

### 3. Clustering (K-Means)

* Applied clustering on employees who left
* Identified behavioral patterns:

  * Low satisfaction employees
  * Overworked employees

### 4. Handling Imbalance

* Used SMOTE to balance dataset

### 5. Model Training

Trained 3 models:

* Logistic Regression
* Random Forest
* Gradient Boosting

### 6. Model Evaluation

* Classification Report
* Confusion Matrix
* ROC-AUC Score

### 7. Risk Segmentation

Employees categorized into:

* Safe (<20%)
* Low Risk (20–60%)
* Medium Risk (60–90%)
* High Risk (>90%)

---

## Results

* Best model: Gradient Boosting
* Evaluation metric: ROC-AUC

---

## Business Impact

* Identify high-risk employees early
* Improve retention strategies
* Optimize HR decision-making

---

## Skills Demonstrated

* Data Preprocessing
* EDA
* Clustering (K-Means)
* Handling Imbalanced Data (SMOTE)
* Model Evaluation
* Business Interpretation

---

##  How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## Author

Furkan Dogan
