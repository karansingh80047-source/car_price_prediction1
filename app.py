from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

# Initialize the Flask application
app = Flask(__name__)

# Load the trained model
model_pipeline = joblib.load('car_price_predictor_model.joblib')


# Home route to serve the HTML form
@app.route('/')
def index():
    return render_template('index.html')


# Endpoint to make predictions
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the input data from the form using request.form.get()
        company = request.form.get('company')
        year = request.form.get('year')
        kms_driven = request.form.get('kms_driven')
        fuel_type = request.form.get('fuel_type')

        # Convert the input into a DataFrame for the model
        input_data = pd.DataFrame({
            'company': [company],
            'year': [year],
            'kms_driven': [kms_driven],
            'fuel_type': [fuel_type]
        })

        # Preprocess the data
        input_data['year'] = pd.to_numeric(input_data['year'], errors='coerce')  # Ensure year is numeric
        input_data['car_age'] = 2025 - input_data['year']  # Calculate car age

        # Drop 'price' if it's present in the input data
        X_new = input_data.drop(columns=['price'], errors='ignore')

        # Make the prediction using the model
        predicted_price = model_pipeline.predict(X_new)

        # Return the prediction as a JSON response
        return jsonify({'predicted_price': predicted_price[0]})

    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/about')
def about():
    return render_template('about.html')


# Main entry point
if __name__ == '__main__':
    app.run(debug=True)
