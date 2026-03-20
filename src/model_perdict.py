import mlflow
import dagshub
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

# 1. Connect to your DAGsHub
dagshub.init(repo_owner='atifali-poit', repo_name='Generative-ai-flow', mlflow=True)

# 2. Get the data so we have something to test (This is where X_test comes from!)
wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(wine.data, wine.target, test_size=0.10, random_state=42)

# 3. Load Version 3 from the Registry
model_uri = "models:/practice model/3"
model = mlflow.pyfunc.load_model(model_uri)

# 4. Grab the first row of your test data
# We use [0:1] to keep it as a 2D array (1 row, 13 columns)
sample_wine = X_test[0:1] 

# 5. Fucking Predict
prediction = model.predict(sample_wine)

print(f"--- Prediction Results ---")
print(f"Input Data (Features): {sample_wine}")
print(f"Predicted Wine Class: {prediction[0]}")
print(f"Actual Wine Class: {y_test[0]}")


