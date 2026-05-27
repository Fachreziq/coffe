from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model dan scaler
model = joblib.load('knn_model.pkl')
scaler = joblib.load('scaler.pkl')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil input dari form
        aroma = float(request.form['aroma'])
        flavor = float(request.form['flavor'])
        aftertaste = float(request.form['aftertaste'])
        acidity = float(request.form['acidity'])
        body = float(request.form['body'])
        balance = float(request.form['balance'])

        # Buat array data
        data = np.array([[
            aroma,
            flavor,
            aftertaste,
            acidity,
            body,
            balance
        ]])

        # Normalisasi data
        data = scaler.transform(data)

        # Prediksi
        prediction = model.predict(data)[0]

        # Tampilkan hasil
        return render_template(
            'index.html',
            prediction=prediction
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction=f'Error: {str(e)}'
        )


if __name__ == '__main__':
    app.run(debug=True)