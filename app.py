from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd

app = Flask(__name__)

# Load model + feature columns
model = pickle.load(open('StudentDropoutRF.pkl', 'rb'))
feature_cols = pickle.load(open('features.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    # Convert input to DataFrame
    input_df = pd.DataFrame([data])

    # Align columns with training data
    input_df = input_df.reindex(columns=feature_cols, fill_value=0)

    # Predict
    prediction = model.predict(input_df)

    return jsonify({'prediction': int(prediction[0])})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)