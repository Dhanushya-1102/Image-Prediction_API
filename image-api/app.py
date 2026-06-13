from flask import Flask, render_template, request
import joblib
import cv2
import numpy as np
import os

app = Flask(__name__)

model = joblib.load("model.pkl")

UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    img = cv2.imread(path)
    img = cv2.resize(img, (64, 64))
    img = img.flatten()

    img = np.array([img])

    prediction = model.predict(img)[0]

    return render_template(
        "index.html",
        prediction=prediction,
        image=path
    )

if __name__ == "__main__":
    app.run(debug=True)