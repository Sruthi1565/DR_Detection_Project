# DR Detection Project — Components and Technology Stack

## 1. Project overview

This repository is an educational diabetic-retinopathy (DR) screening prototype.
It accepts a retinal fundus image and classifies it into one of five stages:

1. `0_normal`
2. `1_mild`
3. `2_moderate`
4. `3_severe`
5. `4_proliferative`

The application combines computer-vision inference, explainability, user accounts,
prediction history, profile analytics, and a retrieval-augmented educational
assistant.

The application is not a clinically validated diagnostic system. Its predictions,
confidence values, heatmaps, and generated explanations require professional
interpretation.

## 2. High-level architecture

```text
Browser
  |
  | HTML forms, JavaScript, JSON, multipart uploads
  v
Flask application
  |
  +-- Authentication and user sessions
  +-- Retinal image prediction
  +-- Prediction history and profile analytics
  +-- RAG educational assistant
  |
  +-- TensorFlow/Keras
  |     +-- DenseNet201
  |     +-- MobileNetV2
  |     +-- Probability-averaging ensemble
  |     +-- Grad-CAM explanation
  |
  +-- SQLAlchemy and SQLite
  |     +-- Users
  |     +-- Predictions
  |
  +-- Hybrid retrieval
        +-- TF-IDF keyword similarity
        +-- Sentence Transformer semantic similarity
        +-- Predicted-stage metadata relevance
        +-- Hosted LLM or local Ollama generation
```

## 3. Application entry point

`app1.py` is the main entry point. Its `create_app()` function:

1. Creates the Flask application.
2. Loads configuration from `config.py`.
3. Creates the static output directory.
4. Initializes SQLAlchemy.
5. Creates missing database tables.
6. Seeds a development user when the user table is empty.
7. Loads the configured CNN model artifacts.
8. Registers the authentication, prediction, history, profile, and assistant
   blueprints.

Start the application with:

```bash
./venv_tf/bin/python app1.py
```

The development server normally listens at `http://127.0.0.1:5000`.

## 4. Configuration

`config.py` contains the central runtime configuration.

### Computer-vision configuration

- Model artifact paths
- Model display names and types
- Input image size: `224 x 224`
- Number of output classes: `5`
- Ordered class names

### Flask configuration

- Session secret
- SQLite database URI
- SQLAlchemy tracking settings

### RAG and LLM configuration

- LLM provider and API endpoint
- Hosted model name and API key
- Ollama fallback settings
- Embedding model name
- Semantic-retrieval switch
- Number of retrieved documents
- Minimum retrieval score

Sensitive values such as `LLM_API_KEY` and the production Flask secret must be
provided through environment variables. They must not be committed to Git.

## 5. Web backend

### Framework

The backend uses Flask and is organized into blueprints under `routes/`.

| Module | Routes | Responsibility |
| --- | --- | --- |
| `routes/auth.py` | `/`, `/login`, `/register`, `/logout` | Accounts and sessions |
| `routes/predict.py` | `/detector`, `/predict` | Upload, inference, Grad-CAM, persistence |
| `routes/history.py` | `/history` | Latest personal predictions |
| `routes/profile.py` | `/profile` | Account details and scan analytics |
| `routes/assistant.py` | `/assistant` | Protected scan-aware RAG questions |

Protected routes use the session-based `login_required` decorator. A signed-in
username identifies the owner of prediction records.

## 6. Frontend

The frontend is server-rendered using Jinja-compatible HTML templates. The main
detector interface is `templates/index.html`.

Frontend responsibilities include:

- Model selection
- Drag-and-drop image upload
- Local image preview
- Prediction progress display
- Predicted stage and confidence display
- Uncertainty warning
- Per-class probability chart
- Original and Grad-CAM image display
- Scan-aware assistant questions
- Safe formatting of assistant paragraphs, bold text, and bullet lists
- Source links
- Light and dark themes

The frontend uses:

- Tailwind CSS from a CDN
- Chart.js for probability charts
- Ionicons for interface icons
- Browser JavaScript and the Fetch API

There is no frontend build pipeline.

## 7. Image preprocessing

`utils/preprocessing.py` prepares uploaded retinal images for inference:

1. Converts uploaded bytes into a NumPy buffer.
2. Decodes the image with OpenCV.
3. Creates a `224 x 224` copy for display.
4. Detects and crops the non-black image region.
5. Resizes the cropped image to `224 x 224`.
6. Applies CLAHE to the LAB lightness channel.
7. Applies a `5 x 5` Gaussian blur.
8. Converts OpenCV BGR ordering to RGB.
9. Normalizes pixels to `[0, 1]` as `float32`.
10. Adds a batch dimension to produce `(1, 224, 224, 3)`.

The saved CNN models were not retrained as part of the LLM/RAG integration.

## 8. Computer-vision models

### DenseNet201

The reconstructed fallback architecture is:

```text
DenseNet201(include_top=False)
-> GlobalAveragePooling2D
-> Dense(1024, ReLU)
-> Dropout(0.5)
-> Dense(5, softmax)
```

Configured artifact: `densenet201_LEGACY_MODEL.h5`.

### MobileNetV2

The reconstructed fallback architecture is:

```text
MobileNetV2(include_top=False)
-> GlobalAveragePooling2D
-> Dense(1024, ReLU)
-> Dropout(0.3)
-> Dense(5, softmax)
```

Configured artifact: `mobilenetv2_FINAL_ATTEMPT.h5`.

### Model loading

`models/model.py` first attempts full Keras model deserialization. If that fails,
it reconstructs the expected architecture and loads the artifact as weights. A
model that cannot be loaded is logged and omitted from the available model set.

### Ensemble

`utils/ensemble.py` implements an unweighted probability average:

```text
ensemble probabilities = mean(DenseNet probabilities, MobileNet probabilities)
```

The class with the largest averaged probability becomes the ensemble prediction.
This is probability averaging, not majority voting and not a trained meta-model.

### Confidence and uncertainty

The displayed confidence is the largest softmax probability multiplied by 100.
Results below 60% are marked uncertain. This threshold is an application warning,
not a clinically calibrated decision boundary.

## 9. Explainability

`utils/gradcam.py` uses `tf-explain` to generate a Grad-CAM visualization from a
convolutional layer. The heatmap shows image regions that influenced the selected
class output.

Grad-CAM does not prove that a prediction is correct and should not be interpreted
as lesion segmentation. The prediction route should ultimately generate the
heatmap from the same model that produced the prediction; ensemble explanations
may require one heatmap per component model.

## 10. Database and persistence

The application uses Flask-SQLAlchemy with SQLite. The database is normally stored
as `instance/predictions.db`.

### User model

Important fields:

- Integer ID
- Unique username
- Full name
- Unique email
- Password hash
- Compatibility role
- Creation timestamp

Passwords are hashed using Werkzeug helpers.

### Prediction model

Important fields:

- Prediction ID
- Owning username
- Original client filename
- Predicted DR class
- Confidence percentage
- Original-image URL
- Heatmap URL
- Model label
- Prediction timestamp

The assistant receives a prediction ID from the detector. Before using its scan
context, the server verifies that the record belongs to the signed-in username.

### Stored files

Resized originals and Grad-CAM outputs are written under `static/` using UUID-based
filenames. A production system should use private object storage, authenticated
access, encryption, and a retention/deletion policy instead of permanent public
static URLs.

## 11. Training script

`train_models.py` contains a two-stage DenseNet201 training workflow:

1. Train a custom classification head while the ImageNet backbone is frozen.
2. Unfreeze part of the backbone and fine-tune with a lower learning rate.

The script uses augmentation, Adam, categorical cross-entropy, early stopping, and
training-history plots. It is separate from application startup. The current web
application uses the existing `.h5` artifacts and does not retrain them.

## 12. RAG assistant

The assistant is described in detail in `LLM_RAG_INTEGRATION.md`. At a high level:

1. The server loads the user's saved stage, confidence, and model label.
2. It searches a curated local medical knowledge base.
3. It combines semantic, keyword, and stage-relevance scores.
4. It sends only the selected passages, structured scan context, and question to
   the configured LLM.
5. It returns an educational answer with source references.

The retinal image, username, email, and password are not sent to the LLM.

## 13. Technology stack

| Area | Technology | Use |
| --- | --- | --- |
| Language | Python 3.10 | Backend, ML, retrieval |
| Web framework | Flask | Routes, sessions, JSON responses |
| ORM | Flask-SQLAlchemy / SQLAlchemy | Database access |
| Database | SQLite | Local users and prediction records |
| Vision inference | TensorFlow 2.10 / Keras | CNN loading and prediction |
| Vision architectures | DenseNet201, MobileNetV2 | Five-class DR classification |
| Image processing | OpenCV | Decoding, cropping, CLAHE, resizing |
| Numerical processing | NumPy | Model tensors and score calculations |
| Explainability | tf-explain | Grad-CAM generation |
| Keyword retrieval | scikit-learn TF-IDF | Exact-term relevance |
| Semantic retrieval | Sentence Transformers | Meaning-based relevance |
| Embedding model | `all-MiniLM-L6-v2` | 384-dimensional text embeddings |
| Local embedding runtime | PyTorch | Sentence Transformer inference |
| Hosted generation | Groq-compatible chat API | Grounded answer generation |
| Optional local generation | Ollama | Local LLM alternative |
| HTTP client | Requests | Hosted and Ollama API calls |
| Templates | HTML/Jinja | Server-rendered pages |
| Styling | Tailwind CSS | Interface styling |
| Charts | Chart.js | Class probability visualization |
| Icons | Ionicons | Interface icons |
| Testing | `unittest` | RAG, API, ownership, and client tests |

## 14. Testing

The focused RAG tests are in `tests/test_rag.py`. They cover:

- Ranked document retrieval
- Semantic matching with different wording
- Stage-aware ranking
- Hosted chat-completions request structure
- Missing API-key validation
- Assistant response and sources
- Empty-question rejection
- Prevention of cross-user prediction access

Run them with:

```bash
./venv_tf/bin/python -m unittest discover -s tests -p 'test_rag.py' -v
```

## 15. Important limitations

- The system has not been clinically validated.
- The repository does not include a reproducible medical test report.
- Confidence values are not clinically calibrated.
- The knowledge base is intentionally small and requires expert review before
  expansion.
- A hosted LLM can be unavailable or rate-limited.
- SQLite and Flask's development server are not intended for production scale.
- The checked requirements include `tensorflow-macos`; non-macOS installation may
  require an operating-system-appropriate TensorFlow package.
- Production handling of retinal images requires stronger privacy and security
  controls.

## 16. Repository map

```text
app1.py                         Application factory and startup
config.py                       Central configuration
models/model.py                 CNN architectures and model loading
utils/preprocessing.py          Image preprocessing
utils/ensemble.py               Single-model and ensemble inference
utils/gradcam.py                Grad-CAM generation
database/db.py                  SQLAlchemy instance
database/models.py              User and Prediction models
routes/auth.py                  Authentication routes
routes/predict.py               Detector and prediction routes
routes/history.py               Personal history
routes/profile.py               Profile analytics
routes/assistant.py             Protected RAG endpoint
rag/knowledge_base.json         Curated retrieval documents
rag/retriever.py                Hybrid retrieval
rag/llm_service.py              Hosted and Ollama clients
rag/service.py                  Prompt construction and orchestration
templates/                      Server-rendered frontend
tests/test_rag.py               Focused RAG tests
train_models.py                 Standalone DenseNet training workflow
```
