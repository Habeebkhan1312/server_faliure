from flask import Flask, render_template, request
import joblib
import numpy as np

# Load the pre-trained model and label encoders
model = joblib.load('failure_type_model.pkl')
label_encoders = joblib.load('label_encoders.pkl')

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract numerical values from the form
        type = float(request.form['type'])
        air_temp = float(request.form['air_temp'])
        process_temp = float(request.form['process_temp'])
        rotational_speed = float(request.form['rotational_speed'])
        torque = float(request.form['torque'])
        tool_wear = float(request.form['tool_wear'])
        

        # Form the feature vector (X) for prediction
        input_data = np.array([[type,air_temp, process_temp, rotational_speed, torque, tool_wear]])

        # Make the prediction using the trained model
        prediction = model.predict(input_data)

        # Decode the predicted failure type
        predicted_failure = label_encoders['Failure Type'].inverse_transform(prediction)[0]

        return render_template('index.html', prediction=predicted_failure)

    except Exception as e:
        return render_template('index.html', prediction="Error: " + str(e))

if __name__ == '__main__':
    app.run(debug=True)
