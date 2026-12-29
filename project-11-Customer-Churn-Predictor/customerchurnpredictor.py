import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import numpy as np

# Read and prepare data
churn = pd.read_csv("TelcoCustomerChurn.csv")
churn = churn.drop(columns="customerID")
churn["Churn"] = churn["Churn"].map({"Yes": 1, "No": 0})
churn["gender"] = churn["gender"].map({"Female": 1, "Male": 0})
churn["Partner"] = churn["Partner"].map({"Yes": 1, "No": 0})
churn["Dependents"] = churn["Dependents"].map({"Yes": 1, "No": 0})
churn["PhoneService"] = churn["PhoneService"].map({"Yes": 1, "No": 0})
churn["PaperlessBilling"] = churn["PaperlessBilling"].map({"Yes": 1, "No": 0})
churn["TotalCharges"] = pd.to_numeric(churn["TotalCharges"], errors="coerce")
churn = churn.dropna().reset_index(drop=True)
x = churn.drop(columns="Churn")
y = churn["Churn"]

# Split data between testing and training
churn_train_x, churn_test_x, churn_train_y, churn_test_y = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=0,
    stratify=y,
)

# Categorize features for processing
numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_features = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]
binary_features = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

# Process features
preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", StandardScaler(), numeric_features),
        (
            "categorical",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_features,
        ),
        ("binary", "passthrough", binary_features),
    ],
    remainder="drop",
)

# Process data and set up model
churn_regression = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000)),
    ],
)

# Fit data to model and test its accuracy
churn_regression.fit(churn_train_x, churn_train_y)
churn_regression_accuracy = churn_regression.score(churn_test_x, churn_test_y)
print(f"Churn Regression accuracy: {churn_regression_accuracy}")

# Graph cumulative sum of churn between dataset and regression
fig, ax = plt.subplots()
ax.plot(np.cumsum(churn["Churn"].values), label="Dataset")
ax.plot(np.cumsum(churn_regression.predict(x)), label="Regression")
ax.set_xlabel("Customer #")
ax.set_ylabel("Cumulative Sum of Churns")
ax.set_title("Customer Churns")
ax.legend()
plt.show()