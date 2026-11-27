# Customer Churn Prediction

CODSOFT Machine Learning Internship - Task 3

## Objective
Predict whether a bank customer is likely to leave using machine learning.

## Dataset
Bank Customer Churn dataset containing 10,000 records.

Source:
https://github.com/sharmaroshan/Churn-Modelling-Dataset

Target column:
Exited (1 = customer left, 0 = customer stayed)

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Model
Random Forest Classifier

## Test Results
- Accuracy: 84.05%
- Churn Precision: 61%
- Churn Recall: 59%
- ROC-AUC: 0.8485

Results are based on a separate test set containing 20% of the data.

## Project Files
- src/train.py: Train and evaluate the model
- src/predict.py: Predict customer churn
- src/test_model.py: Test the model
- requirements.txt: Required Python libraries

## How to Run

Install libraries:
python -m pip install -r requirements.txt

Train:
python src/train.py

Predict:
python src/predict.py

Test:
python src/test_model.py

## Disclaimer
This project is for educational purposes as part of the CODSOFT internship.
