from flask import Flask, render_template, request
import numpy as np
import pickle

# Load the trained model
with open('xgb_Breast Cancer_model.pkl', 'rb') as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # input collection
        # 12 features as input
        features = [float(request.form[f'feature{i}']) for i in range(1, 12)]

        # Reshape and predict
        input_array = np.array([features])
        prediction = model.predict(input_array)[0]
        prediction_proba = model.predict_proba(input_array)[0][1]

        return render_template('index.html',
                               prediction=prediction,
                               probability=round(prediction_proba * 100, 2))
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    app.run(debug=True)
