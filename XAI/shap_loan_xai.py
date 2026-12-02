
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Create a small sample loan dataset
np.random.seed(42)

n = 500

data = pd.DataFrame({
    "Income": np.random.randint(10000, 60000, n),
    "Credit_Score": np.random.randint(300, 850, n),
    "Existing_Debt": np.random.randint(1000, 30000, n),
    "Past_Repayments": np.random.randint(0, 10, n),
    "Coastal_Village": np.random.randint(0, 2, n)
})

# 2. Create sample loan approval labels
score = (
    data["Income"] / 1000
    + data["Credit_Score"] / 50
    - data["Existing_Debt"] / 2000
    + data["Past_Repayments"] * 2
    - data["Coastal_Village"] * 8
)

data["Loan_Approved"] = (score > 25).astype(int)

# 3. Separate input and output
X = data.drop("Loan_Approved", axis=1)
y = data["Loan_Approved"]

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train the machine learning model
model = RandomForestClassifier(
    n_estimators=50, random_state=42
)
model.fit(X_train, y_train)

# 6. Check model accuracy
predictions = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, predictions))

# 7. Apply SHAP explainability
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Handle different SHAP output formats
if isinstance(shap_values, list):
    values = shap_values[1]
elif len(shap_values.shape) == 3:
    values = shap_values[:, :, 1]
else:
    values = shap_values

# 8. Display overall feature importance
print("\nGenerating SHAP feature importance...")
shap.summary_plot(values, X_test)


# 9. Explain one individual prediction
sample = X_test.iloc[[0]]

print("\nSample loan details:")
print(sample)

prediction = model.predict(sample)[0]

print("\nPredicted result:",
      "Approved" if prediction == 1 else "Rejected")


# 10. Generate SHAP waterfall plot

import os
import matplotlib.pyplot as plt
import shap

# Get SHAP values for the approved class
if isinstance(shap_values, list):
    individual_values = shap_values[1][0]
elif len(shap_values.shape) == 3:
    individual_values = shap_values[0, :, 1]
else:
    individual_values = shap_values[0]

# Get expected value
base_value = np.asarray(explainer.expected_value).flatten()

if len(base_value) > 1:
    base_value = base_value[1]
else:
    base_value = base_value[0]

# Create explanation
explanation = shap.Explanation(
    values=individual_values,
    base_values=base_value,
    data=X_test.iloc[0].values,
    feature_names=X_test.columns.tolist()
)

# Create and save waterfall plot
shap.plots.waterfall(explanation, show=False)

plt.savefig(
    "shap_waterfall.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nWaterfall plot saved as shap_waterfall.png")

# Open saved image on Windows
os.startfile("shap_waterfall.png")
