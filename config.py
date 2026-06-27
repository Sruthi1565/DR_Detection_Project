import os

# --- Paths ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
STATIC_FOLDER = os.path.join(BASE_DIR, 'static')

# --- Available Models ---
MODELS = {
    'densenet': {
        'name': 'DenseNet201',
        'description': 'High accuracy research model',
        'weights': os.path.join(BASE_DIR, 'densenet201_LEGACY_MODEL.h5'),
        'type': 'densenet'
    },
    'mobilenet': {
        'name': 'MobileNetV2',
        'description': 'Fast & lightweight model (85% accuracy)',
        'weights': os.path.join(BASE_DIR, 'mobilenetv2_FINAL_ATTEMPT.h5'),
        'type': 'mobilenet'
    }
}

# --- Model Constants ---
CLASS_NAMES = ['0_normal', '1_mild', '2_moderate', '3_severe', '4_proliferative']
IMAGE_SIZE  = (224, 224)
NUM_CLASSES = 5

# --- Flask Config ---
class Config:
    SECRET_KEY                  = os.environ.get('SECRET_KEY', 'change-this-in-production-123')
    SQLALCHEMY_DATABASE_URI     = 'sqlite:///predictions.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False