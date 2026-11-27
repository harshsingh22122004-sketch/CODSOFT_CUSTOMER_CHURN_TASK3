import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("data/Churn_Modelling.csv")

# Remove unnecessary columns
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

# Separate features and target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Load trained model
model = joblib.load("models/customer_churn_model.pkl")

# Make predictions
predictions = model.predict(X)

# Evaluate model
print("Customer Churn Model Testing")
print("----------------------------")
print("Accuracy:", accuracy_score(y, predictions))

print("\nClassification Report:")
print(classification_report(y, predictions))

# Show sample predictions
results = X.head(10).copy()
results["Actual Churn"] = y.head(10)
results["Predicted Churn"] = predictions[:10]

print("\nSample Predictions:")
print(results[["Age", "Geography", "Gender", "Actual Churn", "Predicted Churn"]])
