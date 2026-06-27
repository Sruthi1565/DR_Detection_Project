import numpy as np
from config import CLASS_NAMES

CONFIDENCE_THRESHOLD = 0.60  # Below this = uncertain warning


def predict_single(model, processed_tensor):
    """Run prediction on one model, return probabilities array."""
    preds = model.predict(processed_tensor)
    return preds[0]  # shape: (5,)


def predict_ensemble(models_dict, processed_tensor):
    """
    Average predictions from all loaded models.
    Returns averaged probabilities across all models.
    """
    all_probs = []
    for key, model in models_dict.items():
        probs = predict_single(model, processed_tensor)
        all_probs.append(probs)

    # Average across models
    avg_probs = np.mean(all_probs, axis=0)
    return avg_probs


def interpret_prediction(probs, model_label="Model"):
    """
    Given a probability array, return a full interpretation dict.
    """
    predicted_index = int(np.argmax(probs))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(probs[predicted_index]) * 100
    is_uncertain = confidence < (CONFIDENCE_THRESHOLD * 100)

    # All class probabilities as percentages
    class_probs = [
        {
            "class": CLASS_NAMES[i],
            "label": CLASS_NAMES[i].replace("_", " ").title(),
            "probability": round(float(probs[i]) * 100, 2)
        }
        for i in range(len(CLASS_NAMES))
    ]

    # Severity color for frontend
    severity_colors = {
        '0_normal':        'green',
        '1_mild':          'yellow',
        '2_moderate':      'orange',
        '3_severe':        'red',
        '4_proliferative': 'red'
    }

    return {
        "predicted_class":  predicted_class,
        "predicted_label":  predicted_class.replace("_", " ").title(),
        "confidence":       round(confidence, 2),
        "is_uncertain":     is_uncertain,
        "class_probs":      class_probs,
        "severity_color":   severity_colors.get(predicted_class, "gray"),
        "model_label":      model_label,
        "result_text":      f"{predicted_class.replace('_', ' ').title()} ({confidence:.1f}%) — {model_label}"
    }