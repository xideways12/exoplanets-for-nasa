from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the model and scaler
model = joblib.load('exoplanet_model.joblib')
scaler = joblib.load('scaler.joblib')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        # Get input values from the form
        orbper = float(request.form['orbper'])
        rade = float(request.form['rade'])
        bmasse = float(request.form['bmasse'])
        orbeccen = float(request.form['orbeccen'])

        # Prepare input for prediction
        input_data = np.array([[orbper, rade, bmasse, orbeccen]])
        input_data_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(input_data_scaled)[0]
        prediction = "Potential Exoplanet" if prediction == 1 else "Probably Not an Exoplanet"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)