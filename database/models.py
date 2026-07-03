from datetime import datetime
from database.db import db
from werkzeug.security import generate_password_hash, check_password_hash


class User(db.Model):
    __tablename__ = 'users'
    id         = db.Column(db.Integer, primary_key=True)
    username   = db.Column(db.String(80),  unique=True, nullable=False)
    full_name  = db.Column(db.String(100), nullable=False)
    email      = db.Column(db.String(120), unique=True, nullable=False)
    password   = db.Column(db.String(200), nullable=False)
    # Retained for compatibility with databases created before the app moved
    # to a single user flow. It is not exposed as an account choice.
    role       = db.Column(db.String(20), nullable=False, default='user', server_default='user')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    predictions = db.relationship('Prediction', backref='user_ref', lazy=True,
                                  foreign_keys='Prediction.username',
                                  primaryjoin='User.username == Prediction.username')

    def set_password(self, password):
        self.password = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password, password)

    def total_scans(self):
        return Prediction.query.filter_by(username=self.username).count()

    def last_scan(self):
        return Prediction.query.filter_by(username=self.username)\
                               .order_by(Prediction.timestamp.desc()).first()

    def most_common_stage(self):
        from sqlalchemy import func
        result = db.session.query(Prediction.result, func.count(Prediction.result))\
                           .filter_by(username=self.username)\
                           .group_by(Prediction.result)\
                           .order_by(func.count(Prediction.result).desc()).first()
        return result[0] if result else 'N/A'

    def __repr__(self):
        return f'<User {self.username}>'


class Prediction(db.Model):
    __tablename__ = 'predictions'
    id             = db.Column(db.Integer, primary_key=True)
    username       = db.Column(db.String(80), db.ForeignKey('users.username'), nullable=False)
    image_filename = db.Column(db.String(200), nullable=False)
    result         = db.Column(db.String(50),  nullable=False)
    confidence     = db.Column(db.Float,       nullable=False)
    original_path  = db.Column(db.String(200), nullable=False)
    heatmap_path   = db.Column(db.String(200), nullable=False)
    model_used     = db.Column(db.String(50),  nullable=True)
    timestamp      = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    def __repr__(self):
        return f'<Prediction {self.id} {self.result}>'
