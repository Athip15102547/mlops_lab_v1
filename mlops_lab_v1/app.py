import numpy as np
import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

# โหลดโมเดล
try:
    with open('mlops_lab_v1\iris_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    iris_target_names = ['setosa', 'versicolor', 'virginica']
except FileNotFoundError:
    print("Error: ไม่พบไฟล์โมเดล 'iris_model.pkl'")
    model = None

def _validate_and_prepare_features(payload):
    if not isinstance(payload, dict):
        raise ValueError("รูปแบบ JSON ไม่ถูกต้อง (ต้องเป็น object)")
    if "features" not in payload:
        raise ValueError("ต้องมีคีย์ 'features' ภายใน JSON")

    features = payload["features"]
    if not isinstance(features, (list, tuple)):
        raise ValueError("'features' ต้องเป็น list ยาว 4 ตัวเลข")
    if len(features) != 4:
        raise ValueError(f"'features' ต้องยาว 4 ค่า: ได้ {len(features)}")

    try:
        features = np.array(features, dtype=float).reshape(1, -1)
    except Exception:
        raise ValueError("'features' ต้องเป็นตัวเลขเท่านั้น")

    return features

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': "โมเดลยังไม่พร้อมใช้งาน กรุณาเทรนและบันทึก 'iris_model.pkl' ก่อน"}), 500

    try:
        data = request.get_json(force=True, silent=False)
        X = _validate_and_prepare_features(data)
        pred_idx = int(model.predict(X)[0])
        predicted_class_name = iris_target_names[pred_idx]

        return jsonify({
            'input_features': data['features'],
            'predicted_class': predicted_class_name
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/', methods=['GET'])
def index():
    return "<h1>Iris Prediction API</h1><p>Use the /predict endpoint with a POST JSON: {'features':[sepal_length,sepal_width,petal_length,petal_width]}</p>"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=False)
