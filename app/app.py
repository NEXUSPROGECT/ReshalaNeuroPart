from flask import Flask, request, jsonify
import base64
import requests
import os

from math_solver import solve_math_from_latex
from resize_image import resize_image_bytes

app = Flask(__name__)
BEARER_TOKEN = os.environ.get("SNAP_TOKEN")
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

    small_bytes = resize_image_bytes(image_bytes)

    encoded = base64.b64encode(image_bytes).decode('utf-8')

    external_url = "https://api.snapxam.com/v1/ocr/recognize"
    headers = {
        "Authorization": f"Bearer {BEARER_TOKEN}",
        "Content-Type": "application/json"
    }

    payload = {
        "image_data": f"data:image/png;base64,{encoded}"
    }

    try:
        response = requests.post(external_url, json=payload, headers=headers)
        response.raise_for_status()
    except requests.RequestException as e:
        return jsonify({"error": str(e)}), 500

    latex = response.json().get("latex")

    #Debug str
    print("Latex: ", latex)
    result = solve_math_from_latex(latex)

    #result = {"latex":latex}

    return jsonify(result), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
