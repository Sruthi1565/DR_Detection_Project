from flask import Blueprint, jsonify, request, session

from database.models import Prediction
from rag import answer_question
from routes.auth import login_required


assistant_bp = Blueprint("assistant", __name__)


@assistant_bp.route("/assistant", methods=["POST"])
@login_required
def assistant():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400
    if len(question) > 500:
        return jsonify({"error": "Questions must be 500 characters or fewer."}), 400

    scan_context = None
    prediction_id = payload.get("prediction_id")
    if prediction_id is not None:
        try:
            prediction_id = int(prediction_id)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid prediction identifier."}), 400

        prediction = Prediction.query.filter_by(
            id=prediction_id,
            username=session["username"],
        ).first()
        if prediction is None:
            return jsonify({"error": "Scan result not found."}), 404

        scan_context = {
            "stage_key": prediction.result,
            "stage": prediction.result.replace("_", " ").title(),
            "confidence": prediction.confidence,
            "model": prediction.model_used or "Unknown model",
        }

    try:
        result = answer_question(question, scan_context)
    except ValueError as error:
        return jsonify({"error": str(error)}), 422

    return jsonify(result)
