import os
import sys
import numpy as np
import onnxruntime as ort
from keras_image_helper import create_preprocessor

print("Starting initialization...", file=sys.stderr)

model_name = os.getenv("MODEL_NAME", "hair_classifier_empty.onnx")
print(f"Model name: {model_name}", file=sys.stderr)
print(f"Files in /var/task: {os.listdir('/var/task')}", file=sys.stderr)

def preprocess_pytorch_style(X):
    X = X / 255.0
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    X = X.transpose(0, 3, 1, 2)  
    X = (X - mean) / std
    return X.astype(np.float32)

preprocessor = create_preprocessor(
    preprocess_pytorch_style,
    target_size=(200, 200)
)

print("Loading ONNX model...", file=sys.stderr)
session = ort.InferenceSession(
    model_name, providers=["CPUExecutionProvider"]
)
print("Model loaded successfully!", file=sys.stderr)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

def predict(url):
    X = preprocessor.from_url(url)
    result = session.run([output_name], {input_name: X})
    float_prediction = result[0][0].tolist()
    return float_prediction

def lambda_handler(event, context):
    print(f"Received event: {event}", file=sys.stderr)
    url = event["url"]
    result = predict(url)
    return result