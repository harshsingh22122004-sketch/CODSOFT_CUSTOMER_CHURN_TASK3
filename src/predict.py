import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/customer_churn_model.pkl")

# Sample customer data
customer = pd.DataFrame([{
    "CreditScore": 600,
    "Geography": "France",
    "Gender": "Male",
    "Age": 40,
    "Tenure": 3,
    "Balance": 60000,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 50000
}])

# Predict churn
prediction = model.predict(customer)[0]
probability = model.predict_proba(customer)[0][1]

print("\nCustomer Churn Prediction")
print("------------------------")

if prediction == 1:
    print("Prediction: Customer is likely to leave.")
else:
    print("Prediction: Customer is likely to stay.")

print(f"Churn Probability: {probability:.2%}")
