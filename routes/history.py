from flask import Blueprint, render_template, redirect, url_for, session
from database.models import Prediction
from routes.auth import login_required

history_bp = Blueprint('history', __name__)


@history_bp.route('/history')
@login_required
def history():
    username = session['username']
    role = session.get('role', 'user')

    if role == 'doctor':
        # Doctor sees ALL patients' predictions
        predictions = Prediction.query.order_by(
            Prediction.timestamp.desc()
        ).all()
    else:
        # User sees only their own
        predictions = Prediction.query.filter_by(username=username)\
                                      .order_by(Prediction.timestamp.desc())\
                                      .limit(10).all()

    return render_template('history.html', predictions=predictions, role=role)