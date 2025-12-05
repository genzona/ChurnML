from flask import Flask, jsonify, request, render_template
import pickle
import pandas as pd

app = Flask(__name__)

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/docs')
def docs_page():
    return render_template('docs.html')



@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Required fields
    required_fields = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges"
    ]

    # Validate fields
    missing = [field for field in required_fields if field not in data]
    if missing:
        return jsonify({
            "error": "Missing required fields",
            "missing_fields": missing
        }), 400

    # Convert JSON → DataFrame
    input_data = pd.DataFrame([data])
    print("Received input data:", input_data.shape)

    # Load model dict
    with open('customer_churn_model.pkl', 'rb') as f:
        loaded = pickle.load(f)

    # Extract actual model
    model = loaded["model"]

    # Load encoders
    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    # Encode categorical columns
    for column, encoder in encoders.items():
        input_data[column] = encoder.transform(input_data[column])

    # Match training column order
    input_data = input_data[loaded["features_names"]]

    # Predict
    prediction = model.predict(input_data)
    pred_prob = model.predict_proba(input_data)

    return jsonify({
        "prediction": "Churn" if prediction.tolist()[0] == 1 else "No Churn",
        "probability": pred_prob.tolist()
    })




if __name__ == '__main__':
    app.run(debug=True)