import os
import uuid
import cv2
from datetime import datetime
from flask import Blueprint, render_template, request, redirect, url_for, session, jsonify, current_app
from functools import wraps

from database.db import db
from database.models import Prediction
from utils.preprocessing import preprocess_image
from utils.gradcam import generate_gradcam
from utils.ensemble import predict_single, predict_ensemble, interpret_prediction
from config import CLASS_NAMES, STATIC_FOLDER, MODELS

predict_bp = Blueprint('predict', __name__)


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('auth.login'))
        return f(*args, **kwargs)
    return decorated


@predict_bp.route('/detector')
@login_required
def detector():
    if session.get('role') == 'doctor':
        return redirect(url_for('doctor.dashboard'))
    return render_template('index.html',
                           role=session.get('role', 'user'),
                           models=MODELS)


@predict_bp.route('/predict', methods=['POST'])
@login_required
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    model_key  = request.form.get('model_key', 'densenet')
    all_models = current_app.config['MODELS']

    image_bytes = file.read()
    processed_tensor, original_display_image = preprocess_image(image_bytes)

    if model_key == 'ensemble':
        probs  = predict_ensemble(all_models, processed_tensor)
        result = interpret_prediction(probs, model_label="Ensemble (Both Models)")
    else:
        if model_key not in all_models:
            return jsonify({'error': f'Model "{model_key}" not available'}), 400
        probs  = predict_single(all_models[model_key], processed_tensor)
        result = interpret_prediction(probs, model_label=MODELS[model_key]['name'])

    # Save images
    filename_base     = str(uuid.uuid4())
    heatmap_filename  = f"heatmap_{filename_base}.png"
    original_filename = f"original_{filename_base}.png"
    heatmap_path_os   = os.path.join(STATIC_FOLDER, heatmap_filename)
    original_path_os  = os.path.join(STATIC_FOLDER, original_filename)
    heatmap_path_url  = f'/static/{heatmap_filename}'
    original_path_url = f'/static/{original_filename}'

    cv2.imwrite(original_path_os, original_display_image)
    gradcam_model = all_models.get('densenet') or next(iter(all_models.values()))
    generate_gradcam(gradcam_model, processed_tensor,
                     CLASS_NAMES.index(result['predicted_class']), heatmap_path_os)

    # Save to DB — now includes model_used
    try:
        new_prediction = Prediction(
            username=session['username'],
            image_filename=file.filename,
            result=result['predicted_class'],
            confidence=result['confidence'],
            original_path=original_path_url,
            heatmap_path=heatmap_path_url,
            model_used=result['model_label'],
            timestamp=datetime.utcnow()
        )
        db.session.add(new_prediction)
        db.session.commit()
    except Exception as e:
        print(f"DB save error: {e}")
        db.session.rollback()

    return jsonify({
        'prediction_text': result['result_text'],
        'predicted_class': result['predicted_class'],
        'predicted_label': result['predicted_label'],
        'confidence':      result['confidence'],
        'is_uncertain':    result['is_uncertain'],
        'severity_color':  result['severity_color'],
        'class_probs':     result['class_probs'],
        'model_label':     result['model_label'],
        'heatmap_url':     heatmap_path_url,
        'original_url':    original_path_url,
    })