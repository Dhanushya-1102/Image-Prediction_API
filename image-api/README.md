# Cat vs Dog Image Classification AI

This project is a Machine Learning web application that predicts whether an uploaded image is a Cat or a Dog.

## Project Overview

- Upload an image
- Model predicts Cat or Dog
- Shows result on web page

## Technologies Used

- Python 3.13 / 3.14
- Flask
- OpenCV
- Scikit-learn
- NumPy
- Joblib

## Project Structure

CatDogProject/
│
├── app.py
├── train_model.py
├── model.pkl
│
├── dataset/
│   ├── cats/
│   └── dogs/
│
├── templates/
│   └── index.html
│
└── static/

## Installation

Run this command:

pip install flask opencv-python scikit-learn numpy joblib

## Train Model

Run:

python train_model.py

After training you will get:

Accuracy value
model.pkl saved

## Run Project

Run:

python app.py

Open browser:

http://127.0.0.1:5000

## How to Use

1. Open website
2. Upload image
3. Click Predict
4. See result (Cat or Dog)

## Dataset Structure

dataset/
├── cats/
├── dogs/

## Notes

- Use JPG, PNG, JFIF images
- Minimum 200+ images per class recommended
- Images are resized to 64x64

## Author

Dhanushya Pattem