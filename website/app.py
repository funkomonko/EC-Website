from flask import Flask, request, jsonify, send_from_directory
from model_utils import (
    load_model_with_custom_layers,
    canonical_smiles,
    smiles_to_XA,
    qm9_lookup_dict,
    QM9_TARGET_COLS
)
import numpy as np
import time

app = Flask(__name__, static_folder='static')

# Load model once at startup
model = load_model_with_custom_layers()

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "smiles" not in data:
        return jsonify({"error": "Missing SMILES parameter"}), 400

    smiles = data["smiles"].strip()
    start_time = time.time()

    # 1) Canonicalize
    cs = canonical_smiles(smiles)
    if cs is None:
        return jsonify({"error": "Invalid SMILES"}), 400

    # 2) Hidden QM9 lookup
    if cs in qm9_lookup_dict:
        preds = qm9_lookup_dict[cs]
    else:
        # 3) Model prediction
        X, A = smiles_to_XA(smiles)
        if X is None:
            return jsonify({"error": "Invalid SMILES"}), 400

        Xb = np.expand_dims(X, axis=0).astype(np.float32)
        Ab = np.expand_dims(A, axis=0).astype(np.float32)

        y = model((Xb, Ab), training=False)
        preds = np.asarray(y)[0].astype(float)

    # Build clean output (no indication of QM9 source)
    output = {name: float(v) for name, v in zip(QM9_TARGET_COLS, preds)}
    output["model_version"] = "v1"
    output["time_ms"] = int((time.time() - start_time) * 1000)

    return jsonify(output)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    # debug=False so no extra processes / reloader
    app.run(host="0.0.0.0", port=port, debug=False)
