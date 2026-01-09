from flask import Flask, request, jsonify
import base64
import requests
import os
from PIL import Image

import logging
import traceback

from app.solution_simple.math_solver import solve_math_from_latex
from app.solution_simple.preprocess_image import preprocess_image


app = Flask(__name__)
app.config["DEBUG"] = True
BEARER_TOKEN = os.environ.get("SNAP_TOKEN")
api_version = "/v1"
first_path = "/neuro-part"
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

logging.basicConfig(filename="flask_errors.log", level=logging.ERROR)

@app.route(first_path + api_version + "/solution-simple", methods=["POST"])
def solution_simple():
    try:
        # твой код здесь
        if 'image' not in request.files:
            return jsonify({"error": "no image provided"}), 400

        file = request.files['image']
        mime_type = file.content_type
        image_bytes = file.read()

        try:
            processed_bytes = preprocess_image(image_bytes)
        except Exception as e:
            print(f"Preprocessing error: {e}")
            processed_bytes = image_bytes

        encoded = base64.b64encode(image_bytes).decode('utf-8')

        external_url = "https://api.snapxam.com/v1/ocr/recognize"
        headers = {
            "Authorization": f"Bearer {BEARER_TOKEN}",
            "Content-Type": "application/json"
        }

        payload = {
            "image_data": f"data:image/png;base64,{encoded}"
        }

        response = requests.post(external_url, json=payload, headers=headers)
        response.raise_for_status()

        latex = response.json().get("latex")
        print("Latex: ", latex)
        result = solve_math_from_latex(latex)

        return jsonify(result), 200

    except Exception as e:
        logging.error("Exception in solution_simple:\n%s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)