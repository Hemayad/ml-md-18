#predict.py
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

def load_model(model_path="best_model.joblib"):
    # If the model does not exist, train a default one and save it
    if not os.path.exists(model_path):
        print(f"'{model_path}' not found. Training a default model...")
        data = load_breast_cancer()
        model = RandomForestClassifier(random_state=42)
        model.fit(data.data, data.target)
        joblib.dump(model, model_path)
        print(f"Model trained and saved to '{model_path}'.")
    
    model = joblib.load(model_path)
    return model

def make_prediction(model, input_data):
    prediction = model.predict(input_data)
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(input_data)
            prob_malignant = probabilities[0][0]
            prob_benign = probabilities[0][1]
        except AttributeError:
            if hasattr(model, "decision_function"):
                decision = model.decision_function(input_data)[0]
                prob_benign = 1 / (1 + np.exp(-decision))
                prob_malignant = 1 - prob_benign
            else:
                prob_malignant, prob_benign = 0.5, 0.5
    elif hasattr(model, "decision_function"):
        decision = model.decision_function(input_data)[0]
        prob_benign = 1 / (1 + np.exp(-decision))
        prob_malignant = 1 - prob_benign
    else:
        prob_malignant, prob_benign = 0.5, 0.5
    result = "Malignant" if prediction[0] == 0 else "Benign"
    return {
     "prediction": result,
     "probabilities": {
        "malignant": prob_malignant,
        "benign": prob_benign
     }
    }

if __name__ == "__main__":
  model = load_model()
  data =  load_breast_cancer()
  feature_names = data.feature_names
  sample_input = dict(zip(feature_names, data.data[0]))
  sample_input["mean radius"]=15.0
  sample_input["mean texture"]=18.0
  sample_input["mean perimeter"]=100.0
  input_df = pd.DataFrame(
      [sample_input],
      columns=feature_names
  )
  output = make_prediction(model, input_df)
  print("\nModel loaded successfully!")
  print("\nPrediction:", output["prediction"])
  print("\nPrediction Probabilities:")
  print("Malignant:", output["probabilities"]["malignant"])
  print("Benign:", output["probabilities"]["benign"])
