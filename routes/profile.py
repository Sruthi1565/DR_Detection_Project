from flask import Blueprint, render_template, redirect, url_for, session
from database.models import User, Prediction
from database.db import db
from sqlalchemy import func
from routes.auth import login_required

profile_bp = Blueprint('profile', __name__)


@profile_bp.route('/profile')
@login_required
def profile():
    user = User.query.filter_by(username=session['username']).first()
    if not user:
        return redirect(url_for('auth.logout'))

    predictions = Prediction.query.filter_by(username=user.username)\
                                  .order_by(Prediction.timestamp.desc()).all()

    # Stats
    total_scans = len(predictions)
    last_scan   = predictions[0] if predictions else None

    # Stage distribution for chart
    stage_counts = db.session.query(Prediction.result, func.count(Prediction.result))\
                             .filter_by(username=user.username)\
                             .group_by(Prediction.result).all()
    stage_data = {r: c for r, c in stage_counts}

    # Confidence trend (last 10)
    recent = predictions[:10]
    confidence_trend = [
        {'date': p.timestamp.strftime('%d %b'), 'confidence': p.confidence}
        for p in reversed(recent)
    ]

    # Most common stage
    most_common = max(stage_data, key=stage_data.get) if stage_data else 'N/A'

    # Average confidence
    avg_confidence = round(
        sum(p.confidence for p in predictions) / total_scans, 1
    ) if total_scans > 0 else 0

    return render_template('profile.html',
                           user=user,
                           predictions=predictions,
                           total_scans=total_scans,
                           last_scan=last_scan,
                           stage_data=stage_data,
                           confidence_trend=confidence_trend,
                           most_common=most_common,
                           avg_confidence=avg_confidence)