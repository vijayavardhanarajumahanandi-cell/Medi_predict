"""
serve_predict.py — REST API for Clinical Document Classifier
Usage: python serve_predict.py
Test:
  curl -X POST http://127.0.0.1:8080/predict \
       -H "Content-Type: application/json" \
       -d '{"text": "Patient presents with severe chest pain."}'
"""

from flask import Flask, request, jsonify
import joblib
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'artifacts', 'model.joblib')
model = joblib.load(MODEL_PATH)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    prediction = model.predict([text])[0]
    probas = model.predict_proba([text])[0]
    classes = model.classes_

    prob_dict = {cls.strip(): round(float(p), 4) for cls, p in zip(classes, probas)}
    top_probs = dict(sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:5])

    return jsonify({
        'prediction': prediction.strip(),
        'probabilities': top_probs
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': 'clinical-doc-classifier'})


if __name__ == '__main__':
    print('Starting Clinical Document Classifier API on http://127.0.0.1:8080')
    app.run(host='0.0.0.0', port=8080, debug=False)
