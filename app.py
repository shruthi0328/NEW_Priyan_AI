from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from testing import BeeInference 

app = Flask(__name__)
CORS(app)
# Initialize the inference engine once (highly efficient)
# Ensure your 'artifacts' folder is in the same directory as app.py
try:
    engine = BeeInference("./artifacts")
    print("Model and Scalers loaded successfully.")
except Exception as e:
    print(f"Error loading model artifacts: {e}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from Postman
        data = request.get_json(force=True)
        
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        # Construct the data dictionary exactly as your model expects
        data_dict = {
            "audio_path": data.get("audio_path"),
            "hive temp": float(data.get('hive temp', 0)),
            "hive humidity": float(data.get('hive humidity', 0)),
            "hive pressure": float(data.get('hive pressure', 0)),
            "weather temp": float(data.get('weather temp', 0)),
            "weather humidity": float(data.get('weather humidity', 0)),
            "weather pressure": float(data.get('weather pressure', 0)),
            "rain": float(data.get('rain', 0)),
            "time": float(data.get('time', 0))
        }

        # Run the actual prediction
        prediction = engine.predict(data_dict)
        
        # Return the result to Postman
        return jsonify({
            "status": "success",
            "prediction": prediction
        }), 200

    except Exception as e:
        return jsonify({"error": f"Inference failed: {str(e)}"}), 500

if __name__ == '__main__':
    # host='0.0.0.0' is required for Docker to allow external access
    app.run(host='0.0.0.0', port=5000)