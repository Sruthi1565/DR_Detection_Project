import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask
from config import Config, STATIC_FOLDER
from database.db import db
from database.models import User, Prediction
from models.model import load_all_models
from routes import auth_bp, predict_bp, history_bp, profile_bp, doctor_bp


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    os.makedirs(STATIC_FOLDER, exist_ok=True)

    db.init_app(app)
    with app.app_context():
        db.create_all()
        _seed_default_users()

    app.config['MODELS'] = load_all_models()

    app.register_blueprint(auth_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(profile_bp)
    app.register_blueprint(doctor_bp)

    return app


def _seed_default_users():
    """Create default doctor and user accounts if DB is empty."""
    if User.query.count() == 0:
        doctor = User(username='doctor1', full_name='Dr. Jalaja', email='doctor@drdetector.com', role='doctor')
        doctor.set_password('doctor123')

        user = User(username='user1', full_name='Test User', email='user@drdetector.com', role='user')
        user.set_password('user123')

        db.session.add_all([doctor, user])
        db.session.commit()
        print("✅ Default accounts created: doctor1/doctor123 and user1/user123")


if __name__ == '__main__':
    app = create_app()
    app.run(debug=True)