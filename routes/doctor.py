from flask import Blueprint, render_template, redirect, url_for, session, request
from database.models import User, Prediction
from database.db import db
from sqlalchemy import func
from routes.auth import doctor_required
from datetime import datetime, timedelta

doctor_bp = Blueprint('doctor', __name__)

CLASS_NAMES = ['0_normal', '1_mild', '2_moderate', '3_severe', '4_proliferative']


@doctor_bp.route('/doctor/dashboard')
@doctor_required
def dashboard():
    # Filters from query params
    stage_filter      = request.args.get('stage', '')
    username_filter   = request.args.get('username', '')
    date_filter       = request.args.get('date_range', '30')  # days

    query = Prediction.query

    # Date filter
    if date_filter.isdigit():
        since = datetime.utcnow() - timedelta(days=int(date_filter))
        query = query.filter(Prediction.timestamp >= since)

    # Stage filter
    if stage_filter:
        query = query.filter(Prediction.result == stage_filter)

    # Username/patient filter
    if username_filter:
        query = query.filter(Prediction.username.ilike(f'%{username_filter}%'))

    predictions = query.order_by(Prediction.timestamp.desc()).all()

    # ── Analytics ──
    total_scans = Prediction.query.count()
    today_count = Prediction.query.filter(
        Prediction.timestamp >= datetime.utcnow().replace(hour=0, minute=0, second=0)
    ).count()
    high_risk = Prediction.query.filter(
        Prediction.result.in_(['3_severe', '4_proliferative'])
    ).count()

    # Stage distribution
    stage_counts = db.session.query(Prediction.result, func.count(Prediction.result))\
                             .group_by(Prediction.result).all()
    stage_data = {r: c for r, c in stage_counts}

    # All 5 stages with 0 fallback
    stage_chart = [stage_data.get(s, 0) for s in CLASS_NAMES]

    # Daily scans last 7 days
    daily_data = []
    for i in range(6, -1, -1):
        day = datetime.utcnow() - timedelta(days=i)
        count = Prediction.query.filter(
            func.date(Prediction.timestamp) == day.date()
        ).count()
        daily_data.append({'date': day.strftime('%d %b'), 'count': count})

    # Model usage
    model_usage = db.session.query(Prediction.model_used, func.count(Prediction.model_used))\
                            .group_by(Prediction.model_used).all()
    model_data = {m or 'Unknown': c for m, c in model_usage}

    # Total users
    total_users   = User.query.filter_by(role='user').count()
    total_doctors = User.query.filter_by(role='doctor').count()

    # Avg confidence
    avg_conf_result = db.session.query(func.avg(Prediction.confidence)).scalar()
    avg_confidence  = round(avg_conf_result, 1) if avg_conf_result else 0

    return render_template('doctor_dashboard.html',
                           predictions=predictions,
                           total_scans=total_scans,
                           today_count=today_count,
                           high_risk=high_risk,
                           stage_data=stage_data,
                           stage_chart=stage_chart,
                           stage_names=CLASS_NAMES,
                           daily_data=daily_data,
                           model_data=model_data,
                           total_users=total_users,
                           total_doctors=total_doctors,
                           avg_confidence=avg_confidence,
                           stage_filter=stage_filter,
                           username_filter=username_filter,
                           date_filter=date_filter,
                           class_names=CLASS_NAMES)