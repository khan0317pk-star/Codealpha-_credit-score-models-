# Codealpha-_credit-score-models-

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib

np.random.seed(42)

df = pd.DataFrame({
    'income': np.random.randint(20000, 100000, 500),
    'total_debt': np.random.randint(1000, 50000, 500),
    'used_credit': np.random.randint(500, 20000, 500),
    'credit_limit': np.random.randint(1000, 30000, 500),
    'age': np.random.randint(21, 65, 500),
    'default': np.random.randint(0, 2, 500)
})

df['debt_to_income'] = df['total_debt'] / (df['income'] + 1)
df['credit_utilization'] = df['used_credit'] / (df['credit_limit'] + 1)

X = df.drop(columns=['default'])
y = df['default']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr_model = LogisticRegression(class_weight='balanced', max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=42)
rf_model.fit(X_train, y_train)

lr_preds = lr_model.predict(X_test_scaled)
rf_preds = rf_model.predict(X_test)

lr_probs = lr_model.predict_proba(X_test_scaled)[:, 1]
rf_probs = rf_model.predict_proba(X_test)[:, 1]

print("Logistic Regression")
print(confusion_matrix(y_test, lr_preds))
print(classification_report(y_test, lr_preds))
print(roc_auc_score(y_test, lr_probs))

print("Random Forest")
print(confusion_matrix(y_test, rf_preds))
print(classification_report(y_test, rf_preds))
print(roc_auc_score(y_test, rf_probs))

importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances.head(10))

joblib.dump(rf_model, "credit_model_rf.pkl")
joblib.dump(scaler, "scaler.pkl")
