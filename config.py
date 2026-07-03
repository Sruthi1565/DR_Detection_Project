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
    # RAG assistant. "hosted" works across operating systems and requires an
    # OpenAI-compatible API URL, model name, and API key. Ollama remains optional.
    LLM_PROVIDER                = os.environ.get('LLM_PROVIDER', 'hosted')
    LLM_API_URL                 = os.environ.get('LLM_API_URL', '')
    LLM_API_KEY                 = os.environ.get('LLM_API_KEY', '')
    LLM_MODEL                   = os.environ.get('LLM_MODEL', '')
    LLM_TIMEOUT                 = int(os.environ.get('LLM_TIMEOUT', '60'))
    OLLAMA_BASE_URL             = os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')
    OLLAMA_MODEL                = os.environ.get('OLLAMA_MODEL', 'llama3.2:3b')
    OLLAMA_TIMEOUT              = int(os.environ.get('OLLAMA_TIMEOUT', '60'))
    RAG_TOP_K                   = int(os.environ.get('RAG_TOP_K', '3'))
    RAG_SEMANTIC_ENABLED        = os.environ.get('RAG_SEMANTIC_ENABLED', 'true').lower() not in ('0', 'false', 'no')
    RAG_EMBEDDING_MODEL         = os.environ.get('RAG_EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
    RAG_MIN_SCORE               = float(os.environ.get('RAG_MIN_SCORE', '0.10'))
