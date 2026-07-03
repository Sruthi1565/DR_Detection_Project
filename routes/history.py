from flask import Blueprint, render_template, session
from database.models import Prediction
from routes.auth import login_required

history_bp = Blueprint('history', __name__)


@history_bp.route('/history')
@login_required
def history():
    username = session['username']
    predictions = Prediction.query.filter_by(username=username)\
                                  .order_by(Prediction.timestamp.desc())\
                                  .limit(10).all()

    return render_template('history.html', predictions=predictions)
