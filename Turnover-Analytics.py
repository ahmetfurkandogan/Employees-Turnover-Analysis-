import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE

# Loading data
df = pd.read_csv("HR_comma_sep.csv")

df_encoded = pd.get_dummies(df, drop_first=True) #converting categorical data to numeric (encoding)
print(df.head())


"""
# Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm')
plt.show()

# Distribution Plots
sns.histplot(df['satisfaction_level'], kde=True)
plt.show()
sns.histplot(df['last_evaluation'], kde=True)
plt.show()
sns.histplot(df['average_montly_hours'], kde=True)
plt.show()

# Count vs Turnover
sns.countplot(x='number_project',hue='left',data=df)
plt.show()
"""

# Clustering for left empolyees
left_class = df[df['left']==1]
X_cluster=left_class[['satisfaction_level','last_evaluation']]
kmeans = KMeans(n_clusters=3, random_state=42)
left_class['cluster'] = kmeans.fit_predict(X_cluster)

# Visualization
sns.scatterplot(x='satisfaction_level',y='last_evaluation', hue='cluster', data=left_class)
plt.show()

# Train-Test Split
df = pd.get_dummies(df, drop_first=True)
X = df.drop('left',axis=1)
y = df['left']
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42, stratify=y)

#Handle class (smote)
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train,y_train)

# Model Training

#Logistic Regression
logistic_regression = LogisticRegression(max_iter=1000)
logistic_regression.fit(X_train_smote,y_train_smote)
y_pred_logistic_regression = logistic_regression.predict(X_test)

#Random Forest 
random_forest = RandomForestClassifier()
random_forest.fit(X_train_smote, y_train_smote)
y_pred_random_forest = random_forest.predict(X_test)

# Gradient Boosting
gradient_boosting = GradientBoostingClassifier()
gradient_boosting.fit(X_train_smote,y_train_smote)
y_pred_gradient_boosting = gradient_boosting.predict(X_test)

# Function for evaulating
def evaluate_model(y_test,y_pred, model):
    print("model: ", model)
    print(classification_report(y_test,y_pred))
    print("confusion matrix:\n",confusion_matrix(y_test,y_pred))

# Evaluate each models
evaluate_model(y_test, y_pred_logistic_regression, "logistic regression")
evaluate_model(y_test, y_pred_random_forest, "random forest")
evaluate_model(y_test,y_pred_gradient_boosting, "gradient boosting")

# ROC-AUC-CURVE 
y_prob = gradient_boosting.predict_proba(X_test)[:,1]

roc_score = roc_auc_score(y_test, y_prob)
print("ROC AUC: ", roc_score)

fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

# Risk Segmentation
df_test = X_test.copy()
df_test['probability'] = y_prob

def risk_zone(p):
    if p < 0.2:
        return "Safe"
    elif p < 0.6:
        return "Low Risk"
    elif p < 0.9:
        return "Medium Risk"
    else:
        return "High Risk"

df_test['risk_zone'] = df_test['probability'].apply(risk_zone)