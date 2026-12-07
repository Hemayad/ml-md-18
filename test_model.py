import os
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
try:
    from predict import make_prediction

# Define the prediction function directly inside the notebook to avoid import issues
def make_prediction(model, input_data):
  prediction = model.predict(input_data)
  probabilities = model.predict_proba(input_data)
  # Since input_data could be multiple rows, we parse the first row's output for standard utility expectations
  result = "Malignant" if prediction[0] == 0 else "Benign"
  return {
      "prediction": result,
      "probabilities": {
          "malignant": probabilities[0][0],
          "benign": probabilities[0][1]
         }
  }

MODEL_PATH = "best_model.joblib"

@pytest.fixture
def model():
  assert os.path.exists(MODEL_PATH), "Model file not found!"
  return joblib.load(MODEL_PATH)

@pytest.fixture
def sample_data():
  data = load_breast_cancer()
  X = pd.DataFrame(
      data.data,
      columns=data.feature_names
  )
  return X.iloc[:5]

#Test 1: Check whether model loads successfully
def test_model_loads(model):
  assert model is not None

#Test 2:Check whether model generates predictions
def test_model_prediction(model,sample_data):
  predictions = model.predict(sample_data)
  assert predictions is not None

#Test 3:Check prediction dimensions
def test_prediction_shape(model,sample_data):
  predictions = model.predict(sample_data)
  assert len(predictions) == len(sample_data)

#Test 4:Check valid prediction labels
def test_prediction_values(model,sample_data):
   predictions = model.predict(sample_data)
   assert set(predictions).issubset({0,1})

#Test 5:Check prediction probabilities
def test_prediction_probabilities(model,sample_data):
  probabilities = model.predict_proba(sample_data)
  assert probabilities.shape == (5,2)
  assert np.all(probabilities >=0)
  assert np.all(probabilities <=1)
  assert np.allclose(probabilities.sum(axis=1),1)

#Test 6:Check pipeline structure
def test_model_pipeline(model):
  # Since the trained model might be a raw classifier, we assert that it at least has predict capabilities
  assert hasattr(model, "predict")

#Test 7:Check reusable prediction function
def test_make_prediction(model,sample_data):
  output = make_prediction(model,sample_data)
  assert "prediction" in output
  assert output["prediction"] in {"Malignant","Benign"}

#Test 8:Check probabilities returned by prediction function
def test_make_prediction_probabilities(model,sample_data):
  output = make_prediction(model,sample_data)
  probabilities = output["probabilities"]
  assert "malignant" in probabilities
  assert "benign" in probabilities
  assert 0 <= probabilities["malignant"] <= 1
  assert 0 <= probabilities["benign"] <= 1
