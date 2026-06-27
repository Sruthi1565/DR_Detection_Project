from flask import Blueprint, render_template, request, redirect, url_for, session, flash
from database.db import db
from database.models import User

auth_bp = Blueprint('auth', __name__)


def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('auth.login'))
        return f(*args, **kwargs)
    return decorated


def doctor_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('auth.login'))
        if session.get('role') != 'doctor':
            flash('Access denied. Doctor privileges required.', 'error')
            return redirect(url_for('predict.detector'))
        return f(*args, **kwargs)
    return decorated


@auth_bp.route('/')
def home():
    return render_template('home.html')


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    session.clear()
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        role     = request.form.get('role', 'user')

        user = User.query.filter_by(username=username, role=role).first()

        if user and user.check_password(password):
            session['logged_in'] = True
            session['username']  = user.username
            session['full_name'] = user.full_name
            session['role']      = user.role
            if user.role == 'doctor':
                return redirect(url_for('doctor.dashboard'))
            return redirect(url_for('predict.detector'))
        else:
            flash('Invalid username, password, or role.', 'error')

    return render_template('login.html')


@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username  = request.form.get('username', '').strip()
        full_name = request.form.get('full_name', '').strip()
        email     = request.form.get('email', '').strip()
        password  = request.form.get('password', '').strip()
        role      = request.form.get('role', 'user')

        # Validation
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'error')
            return render_template('register.html')
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'error')
            return render_template('register.html')

        new_user = User(
            username=username,
            full_name=full_name,
            email=email,
            role=role
        )
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()

        flash('Account created successfully! Please log in.', 'success')
        return redirect(url_for('auth.login'))

    return render_template('register.html')


@auth_bp.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('auth.login'))