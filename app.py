import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import traceback # Import the traceback module

app = Flask(__name__)
CORS(app) 

try:
    model = joblib.load('model.pkl')
    encoder = joblib.load('encoder.pkl')
    print("Model and Encoder loaded successfully!")
except FileNotFoundError:
    print("Error: Model or encoder not found. Please run train_model.py first.")
    model = None
    encoder = None

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or encoder is None:
        return jsonify({'error': 'Model or encoder not loaded.'}), 500

    data = request.get_json(force=True)
    print("Received data:", data)

    try:
        # Extract features from the request
        soil_type = data['soil_type']
        rainfall = float(data['rainfall_mm'])
        temperature = float(data['temperature_c'])
        fertilizer = data['fertilizer']

        # Create a DataFrame with the same columns and order as the training data
        new_data = pd.DataFrame({
            'soil_type': [soil_type],
            'rainfall_mm': [rainfall],
            'temperature_c': [temperature],
            'fertilizer': [fertilizer],
        })

        # Preprocess the categorical features using the loaded encoder
        categorical_features = ['soil_type', 'fertilizer']
        X_categorical = encoder.transform(new_data[categorical_features]).toarray()
        
        # Combine numerical and one-hot encoded features
        X_final = np.concatenate([new_data.drop(columns=categorical_features), X_categorical], axis=1)

        # Make the prediction
        prediction = model.predict(X_final)[0]

        return jsonify({
            'yield_prediction': float(prediction)
        })

    except Exception as e:
        # Print a detailed error message to the terminal
        print("An error occurred during prediction:")
        traceback.print_exc() # This will show the exact line of the error
        return jsonify({'error': 'An internal server error occurred.'}), 500

if __name__ == '__main__':
    app.run(port=5000, debug=True)