import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, jsonify, redirect, url_for, session, flash, send_from_directory
import uuid # For creating unique filenames
from datetime import datetime # --- NEW DATABASE IMPORT ---

# --- 1. Keras and XAI Imports ---
from tensorflow.keras.models import Model
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tf_explain.core.grad_cam import GradCAM 
from flask_sqlalchemy import SQLAlchemy # --- NEW DATABASE IMPORT ---

# --- 2. Initialize the Flask App ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_super_secret_key_123'
# --- NEW DATABASE CONFIG ---
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///predictions.db' # This creates a 'predictions.db' file
db = SQLAlchemy(app)
# --- END OF NEW DATABASE CONFIG ---

# --- 3. Define Model Constants ---
WEIGHTS_PATH = 'densenet201_LEGACY_MODEL.h5' # Using the legacy file
CLASS_NAMES = ['0_normal', '1_mild', '2_moderate', '3_severe', '4_proliferative']
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 5

# --- 4. Define Database Model ---
class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), nullable=False)
    image_filename = db.Column(db.String(200), nullable=False)
    result = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    original_path = db.Column(db.String(200), nullable=False)
    heatmap_path = db.Column(db.String(200), nullable=False)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    def __repr__(self):
        return f'<Prediction {self.id} {self.result}>'
# --- END OF DATABASE MODEL ---

# --- 5. Create the Model Structure ---
def create_model():
    base_model = DenseNet201(weights=None, include_top=False, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

# --- 6. Load the Model and Weights ---
print("Creating model structure...")
model = create_model()
print("Loading model weights...")
model.load_weights(WEIGHTS_PATH)
print("Model loaded successfully.")

# --- 7. The Advanced Pre-processing Function ---
def preprocess_image(image_bytes):
    # This function remains the same
    image = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image, cv2.IMREAD_COLOR)

    original_display_image = cv2.resize(image, IMAGE_SIZE) 

    image = image.astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(gray))
    if w > 0 and h > 0:
        image = image[y:y+h, x:x+w]
        image = cv2.resize(image, (IMAGE_SIZE[0], IMAGE_SIZE[1]))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    image = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    
    image = cv2.GaussianBlur(image, (5, 5), 0)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    processed_tensor = image.astype(np.float32) / 255.0
    processed_tensor = np.expand_dims(processed_tensor, axis=0) 
    
    return processed_tensor, original_display_image

# --- 8. Define Web Page Routes (Login, Logout, etc.) ---

@app.route('/')
def home():
    return render_template('home.html')

# --- UPDATED Login Route ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    session.pop('logged_in', None)
    
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        # --- Check for ADMIN user ---
        if username == 'admin' and password == 'password':
            session['logged_in'] = True
            session['username'] = 'admin'
            session['role'] = 'admin' # Set the role
            return redirect(url_for('detector'))
            
        # --- NEW: Check for a NORMAL user ---
        elif username == 'user' and password == 'user123':
            session['logged_in'] = True
            session['username'] = 'user'
            session['role'] = 'user' # Set the role
            return redirect(url_for('detector'))
            
        else:
            flash('Invalid username or password', 'error')
            return render_template('login.html')
            
    return render_template('login.html')
# --- END OF UPDATE ---

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    session.pop('username', None)
    session.pop('role', None) # --- NEW: Clear the role on logout ---
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

# --- UPDATED Detector Route (Protected) ---
@app.route('/detector')
def detector():
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    
    # This route no longer needs to fetch history.
    # We just pass the role for the header.
    role = session.get('role', 'user')
    return render_template('index.html', role=role)
# --- END OF UPDATE ---

# --- NEW: History Page Route (Protected) ---
@app.route('/history')
def history():
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    
    # --- Fetch predictions based on role ---
    username = session['username']
    role = session.get('role', 'user') # Default to 'user' if role isn't set
    
    user_predictions = []
    if role == 'admin':
        # Admin sees all predictions
        user_predictions = Prediction.query.order_by(Prediction.timestamp.desc()).limit(20).all()
    else:
        # Normal user sees only their own predictions
        user_predictions = Prediction.query.filter_by(username=username).order_by(Prediction.timestamp.desc()).limit(10).all()
    
    # Pass the list of predictions AND the role to the new history.html page
    return render_template('history.html', predictions=user_predictions, role=role)
# --- END OF NEW ROUTE ---

# --- 9. UPDATED Predict Function (with XAI & DB Save) ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'logged_in' not in session:
        return jsonify({'error': 'Unauthorized. Please log in.'}), 401

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    if file:
        image_bytes = file.read()
        
        # 1. Pre-process the image
        processed_tensor, original_display_image = preprocess_image(image_bytes)
        
        # 2. Get Prediction
        prediction = model.predict(processed_tensor)
        predicted_class_index = np.argmax(prediction[0])
        predicted_class_name = CLASS_NAMES[predicted_class_index]
        confidence = np.max(prediction[0]) * 100
        result_text = f"Result: {predicted_class_name} ({confidence:.2f}%)"

        # --- 3. GENERATE GRAD-CAM (XAI) ---
        filename_base = str(uuid.uuid4())
        heatmap_filename = f"heatmap_{filename_base}.png"
        original_filename = f"original_{filename_base}.png"

        heatmap_path_os = os.path.join('static', heatmap_filename)
        original_path_os = os.path.join('static', original_filename)
        
        # URL paths for the database and frontend
        heatmap_path_url = f'/static/{heatmap_filename}'
        original_path_url = f'/static/{original_filename}'

        cv2.imwrite(original_path_os, original_display_image)

        last_conv_layer = None
        for layer in reversed(model.layers):
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D)):
                last_conv_layer = layer
                break
        if last_conv_layer is None:
             last_conv_layer = model.get_layer('relu')

        explainer = GradCAM()
        data = (processed_tensor, None) 
        grid = explainer.explain(
            data,
            model,
            class_index=predicted_class_index,
            layer_name=last_conv_layer.name
        )
        explainer.save(grid, '.', heatmap_path_os)

        # --- 4. NEW: Save Prediction to Database ---
        try:
            username = session['username'] # Get username from session
            new_prediction = Prediction(
                username=username,
                image_filename=file.filename, # Save the original file name
                result=predicted_class_name,
                confidence=round(confidence, 2),
                original_path=original_path_url,
                heatmap_path=heatmap_path_url,
                timestamp=datetime.utcnow()
            )
            db.session.add(new_prediction)
            db.session.commit()
            print("Prediction saved to database.")
        except Exception as e:
            print(f"Error saving to database: {e}")
            db.session.rollback()
        # --- END OF DB SAVE ---

        # 5. Send back the prediction AND the new image URLs
        return jsonify({
            'prediction_text': result_text,
            'heatmap_url': heatmap_path_url,
            'original_url': original_path_url
        })

# --- 10. Run the App ---
if __name__ == '__main__':
    # Create the static folder if it doesn't exist
    if not os.path.exists('static'):
        os.makedirs('static')
    
    # --- NEW: Create the database tables ---
    with app.app_context():
        db.create_all()
    # --- END OF DB CREATE ---
    
    app.run(debug=True)