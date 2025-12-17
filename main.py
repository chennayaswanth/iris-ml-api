from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("iris_model.pkl")

@app.get("/")
def home():
    return {"message": "Iris ML API is running"}

@app.post("/predict")
def predict(data: dict):
    features = np.array([[
        data["sepal_length"],
        data["sepal_width"],
        data["petal_length"],
        data["petal_width"]
    ]])

    prediction = model.predict(features)[0]

    classes = ["setosa", "versicolor", "virginica"]
    return {"prediction": classes[prediction]}
