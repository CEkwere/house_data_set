
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template

# Initialize the Flask application
app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('models/random_forest_housing_model.joblib')
    print("Model loaded successfully.")
except FileNotFoundError:
    model = None
    print("Error: Model file not found.")

# Define the expected feature order
feature_names = [
    'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
    'Population', 'AveOccup', 'Latitude', 'Longitude'
]

@app.route('/')
def home():
    """Render the home page with the input form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receive input data, make a prediction, and return it."""
    if model is None:
        return jsonify({'error': 'Model is not loaded.'}), 500

    try:
        # Get data from the POST request
        data = request.get_json(force=True)
        
        # Create a DataFrame from the input data using the defined feature order
        # The user's sample had values as lists, so we extract the first element.
        input_data = {key: [data[key][0]] for key in feature_names}
        input_df = pd.DataFrame.from_dict(input_data)
        
        # Ensure columns are in the correct order
        input_df = input_df[feature_names]

        # Make a prediction
        prediction = model.predict(input_df)

        # Return the prediction as JSON
        # We convert the numpy array to a list for JSON serialization
        return jsonify({'prediction': prediction.tolist()})

    except Exception as e:
        # Return an error message if something goes wrong
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Run the app
    app.run(debug=True, port=5000)
