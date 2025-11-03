from flask import Flask, request, jsonify
from model import InferenceModel
from preprocessor_image import preprocess_image_bytes
from math_solver import solve_math_from_latex

app = Flask(__name__)
model = InferenceModel()

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    """
    Ожидает multipart/form-data с полем 'image' (файл фото).
    Возвращает JSON:
    {
      "ok" : "..."
      "latex": "...",
      "parsed": "...",
      "solution": [...],
      "steps": [...]
    }
    """

    if 'image' not in request.files:
        return jsonify({"error": "no image provided"}), 400

    file = request.files['image']
    image_bytes = file.read()

    # Предобработка (возвращает PIL image или numpy array, см. utils)
    img = preprocess_image_bytes(image_bytes)

    # Инференс модели → latex, confidence
    latex = model.infer(img)

    result = solve_math_from_latex(latex)

    return jsonify(result), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
