# DR Detection Project — Functional Understanding

## 1. Purpose and scope

This repository implements a Flask web application for classifying retinal fundus images into five diabetic retinopathy (DR) stages:

1. `0_normal`
2. `1_mild`
3. `2_moderate`
4. `3_severe`
5. `4_proliferative`

The application supports user accounts, retinal-image inference with DenseNet201 or MobileNetV2, a simple probability-averaging ensemble, Grad-CAM visual explanations, personal prediction history, and profile statistics.

This document describes the behavior found in the repository as inspected on 2026-06-27. It distinguishes implemented behavior from UI claims and highlights inconsistencies that affect running or maintaining the project.

## 2. Application entry point

`app1.py` is the application entry point. It uses blueprints, database-backed users, hashed passwords, two models plus ensemble, profiles, and personal scan history. Run it with:

```bash
python app1.py
```

The application defaults to Flask's development server with `debug=True` and port 5000.

## 3. High-level architecture

```text
Browser
  |
  | HTML forms / fetch('/predict')
  v
Flask application factory (app1.py)
  |
  +-- auth blueprint -------- registration, login, logout, user sessions
  +-- predict blueprint ----- upload, preprocessing, inference, Grad-CAM, persistence
  +-- history blueprint ----- personal prediction history
  +-- profile blueprint ----- account details and personal scan analytics
  |
  +-- SQLAlchemy ------------ SQLite: users and predictions
  |
  +-- TensorFlow/Keras
       +-- DenseNet201 model
       +-- MobileNetV2 model
       +-- averaged ensemble
       +-- tf-explain Grad-CAM
```

The application is server-rendered with Jinja templates. Tailwind CSS, Chart.js, and Ionicons are loaded from public CDNs; there is no frontend build step.

## 4. Startup lifecycle

`app1.create_app()` performs the following work synchronously:

1. Creates a Flask application and loads `Config` from `config.py`.
2. Creates the `static/` directory if it is absent.
3. Initializes Flask-SQLAlchemy.
4. Calls `db.create_all()` to create database tables.
5. Seeds one default user when the `users` table is empty.
6. Loads every model declared in `config.MODELS` into memory.
7. Stores loaded model objects in `app.config['MODELS']`.
8. Registers the four blueprints.
9. Starts the development server when invoked directly.

Model loading is part of application startup, so the server does not begin accepting requests until model construction and weight loading finish. A model that cannot be loaded is logged and omitted rather than preventing startup. The application was locally validated against the included artifacts: both models loaded successfully using the weights-only fallback.

### Default account

The first startup creates `user1` with password `user123` and display name “Test User”. Passwords are stored as Werkzeug password hashes. Seeding occurs only when there are zero users.

## 5. Configuration and storage

`config.py` is the central runtime configuration:

- Project root: directory containing `config.py`.
- Static output directory: `<project>/static`.
- Database URI: `sqlite:///predictions.db`.
- Input shape: `224 x 224 x 3`.
- Output classes: five ordered DR stages.
- DenseNet artifact: `densenet201_LEGACY_MODEL.h5`.
- MobileNet artifact: `mobilenetv2_FINAL_ATTEMPT.h5`.
- Session secret: `SECRET_KEY` environment variable, otherwise a checked-in development fallback.

Because the SQLite URI is relative, Flask-SQLAlchemy places the active database in Flask's instance directory, normally:

```text
instance/predictions.db
```

Generated originals and heatmaps are written to `static/` and served by Flask at `/static/<filename>`. Filenames use UUIDs, so scans do not overwrite each other. There is no retention or cleanup job, so these files grow indefinitely.

## 6. Authentication and access

### Registration

`GET/POST /register` creates a standard `User` after checking that username and email are unique. There is one account type and no role selection.

### Login

`GET/POST /login` clears the existing session, then checks username and password. A valid login stores:

- `logged_in`
- `username`
- `full_name`

Users are redirected to `/detector` after login.

### Access rules

| Capability | Anonymous | Signed-in user |
| --- | ---: | ---: |
| Home, login, registration | Yes | Yes |
| Detector and prediction | No | Yes |
| Personal profile | No | Yes |
| Prediction history | No | Own latest 10 |

Access is session-based. `login_required` protects the detector, prediction, history, and profile pages. Logout is a state-changing `GET /logout` request that clears the session.

## 7. Prediction workflow

### Browser behavior

The active detector is `templates/index.html`. A user:

1. Selects DenseNet201, MobileNetV2, or Ensemble.
2. Chooses or drops an image in the browser.
3. Sees a local preview.
4. Clicks **Detect**.
5. The browser sends multipart form data containing `file` and `model_key` to `POST /predict`.
6. The page displays the predicted stage, confidence, uncertainty warning, class probability chart, original image, and heatmap.

The progress bar is a client-side timed animation; it does not report real backend progress.

### Server-side preprocessing

`utils.preprocessing.preprocess_image()`:

1. Decodes uploaded bytes with OpenCV in BGR format.
2. Creates a directly resized `224 x 224` copy for display/storage.
3. Finds the non-black bounding rectangle and crops to it.
4. Resizes the cropped image to `224 x 224`.
5. Applies CLAHE contrast enhancement to the LAB lightness channel.
6. Applies a `5 x 5` Gaussian blur.
7. Converts BGR to RGB.
8. Normalizes pixel values to `[0, 1]` as `float32`.
9. Adds a batch dimension, producing shape `(1, 224, 224, 3)`.

This inference preprocessing is more elaborate than the validation preprocessing in `train_models.py`, which only rescales images. That train/inference difference can affect model behavior.

### Model execution

- **DenseNet:** runs the loaded DenseNet201 model once.
- **MobileNet:** runs the loaded MobileNetV2 model once.
- **Ensemble:** runs every successfully loaded model and takes an unweighted arithmetic mean of their five probability vectors.

The selected class is the index with maximum probability. Confidence is the selected probability multiplied by 100. Results below 60% confidence are marked `is_uncertain`; the UI advises professional review and potentially retaking the scan. The threshold is only a warning and does not suppress or alter the prediction.

The response also contains all five class probabilities and a severity color:

- Normal: green
- Mild: yellow
- Moderate: orange
- Severe or proliferative: red

### Explainability

`utils.gradcam.generate_gradcam()` finds the last `Conv2D` or `SeparableConv2D` layer, then uses `tf-explain` to generate and save a Grad-CAM image.

Important current behavior: the prediction route chooses DenseNet for Grad-CAM whenever DenseNet is loaded, regardless of whether the prediction came from MobileNet or the ensemble. It also uses the final predicted class index with that DenseNet explanation. Therefore, MobileNet and ensemble heatmaps are not explanations of the actual selected inference computation. If DenseNet is unavailable, it falls back to the first loaded model.

Grad-CAM errors are caught and logged, but the route ignores the returned failure flag and still returns a heatmap URL. A failed generation can therefore produce a broken image in the UI.

### Persistence and response

Before responding, the route saves the resized original and heatmap, then attempts to insert a `Prediction` record. Database errors are rolled back and logged but do not fail the HTTP response. The JSON response includes:

- Human-readable prediction text
- Internal class and display label
- Confidence and uncertainty flag
- Per-class probabilities
- Severity color
- Model label
- Original and heatmap URLs

## 8. Data model

### `users`

| Field | Meaning |
| --- | --- |
| `id` | Integer primary key |
| `username` | Unique login name and logical prediction owner |
| `full_name` | Display name |
| `email` | Unique email |
| `password` | Password hash |
| `role` | Compatibility field fixed to `user`; not exposed in the application flow |
| `created_at` | UTC creation timestamp |

### `predictions`

| Field | Meaning |
| --- | --- |
| `id` | Integer primary key |
| `username` | Foreign key to `users.username` |
| `image_filename` | Original client-side filename |
| `result` | Internal DR class string |
| `confidence` | Winning probability as a percentage |
| `original_path` | Public static URL for resized original |
| `heatmap_path` | Public static URL for Grad-CAM output |
| `model_used` | Display label for model/ensemble used |
| `timestamp` | UTC prediction timestamp |

The relationship uses mutable username text rather than user ID. There is no migration framework; `db.create_all()` creates missing tables but does not upgrade an existing schema when columns change.

## 9. Pages and routes

| Method and route | Blueprint | Function |
| --- | --- | --- |
| `GET /` | auth | Public landing page |
| `GET, POST /login` | auth | User authentication |
| `GET, POST /register` | auth | New user registration |
| `GET /logout` | auth | Clear session and return to login |
| `GET /detector` | predict | Retinal scan detector |
| `POST /predict` | predict | Image inference, XAI generation, and persistence |
| `GET /history` | history | Signed-in user's latest 10 predictions |
| `GET /profile` | profile | Personal account, aggregate stats, and all personal scans |

### Profile analytics

The profile page derives total scans, latest scan, stage distribution, last-ten confidence trend, most common stage, average confidence, and complete personal history.

## 10. ML model definitions and artifacts

### DenseNet201

The fallback architecture is:

```text
DenseNet201(include_top=False, weights=None)
-> GlobalAveragePooling2D
-> Dense(1024, ReLU)
-> Dropout(0.5)
-> Dense(5, softmax)
```

Bundled artifact size is approximately 83 MB.

### MobileNetV2

The fallback architecture is:

```text
MobileNetV2(include_top=False, weights=None)
-> GlobalAveragePooling2D
-> Dense(1024, ReLU)
-> Dropout(0.3)
-> Dense(5, softmax)
```

Bundled artifact size is approximately 40 MB.

For both files, the loader first attempts `tf.keras.models.load_model()`, then reconstructs the expected architecture and calls `load_weights()` if full-model deserialization fails. In the checked environment, full loading failed on the saved `batch_shape` configuration and both weights-only fallbacks succeeded.

## 11. Training pipeline

`train_models.py` is a standalone DenseNet201 training script, not part of web-app startup. It expects class-folder datasets under:

```text
data/train/<class-name>/
data/valid/<class-name>/
```

Training has two stages:

1. Freeze an ImageNet-pretrained DenseNet201 base and train the custom head for 15 epochs using augmented images.
2. Unfreeze the base, keep its first 150 layers frozen, lower the learning rate, and fine-tune up to a total of 40 epochs with early stopping on validation accuracy.

The script writes `densenet201_dr_model_final.h5` and `densenet201_final_training_history_final.png`. These names do not match the DenseNet artifact configured for inference. No MobileNet training code is present in this repository, even though a MobileNet model artifact is included.

`create_folders.py` creates `data/train` and `data/validation`, while the training script reads `data/valid`. One of those paths must be changed before the helper and training script work together.

## 12. Repository map

| Path | Responsibility |
| --- | --- |
| `app1.py` | Current app factory, database initialization, seeding, model startup |
| `config.py` | Paths, model registry, class order, Flask configuration |
| `database/db.py` | Shared SQLAlchemy extension |
| `database/models.py` | User and Prediction ORM models |
| `models/model.py` | Network construction and robust artifact loading |
| `routes/auth.py` | Sessions, registration, and login |
| `routes/predict.py` | Detector page and prediction API |
| `routes/history.py` | Personal prediction history page |
| `routes/profile.py` | Personal statistics and history |
| `utils/preprocessing.py` | Fundus-image preprocessing |
| `utils/ensemble.py` | Single/ensemble inference and result formatting |
| `utils/gradcam.py` | Grad-CAM generation |
| `templates/` | Server-rendered pages and inline browser logic |
| `train_models.py` | Standalone DenseNet training/fine-tuning |
| `create_folders.py` | Dataset class-directory helper |
| `*.h5` | Bundled trained model artifacts |

The repository also contains local virtual environments (`venv_tf/` and `venv_tf_py39/`). They are generated machine-specific dependencies, not application logic, and both are ignored by Git.

## 13. Dependencies and external runtime requirements

The backend depends primarily on Flask, Flask-SQLAlchemy, TensorFlow/Keras 2.10, OpenCV, NumPy, `tf-explain`, Pillow, Matplotlib, Pandas, and scikit-learn. The requirements file pins `tensorflow-macos`, so it is specifically oriented toward macOS rather than being portable unchanged to Linux or Windows.

The UI requires network access for Tailwind CSS, Chart.js, Ionicons, and the landing-page hero image. Core inference remains local, but pages can lose styling, icons, charts, or remote imagery when offline.

## 14. Current gaps and risks

These are current-state observations, ordered roughly by functional impact:

1. **Explanation/model mismatch:** MobileNet and ensemble results normally receive a DenseNet Grad-CAM, so the displayed explanation is not faithful to the selected model.
2. **Medical positioning:** the landing page describes diagnoses and displays accuracy claims, but the application has no clinical-use controls, calibration evidence, audit workflow, or prominent non-diagnostic disclaimer.
3. **Unverified and inconsistent accuracy text:** the UI contains 82.8%, 87.8%, and 85% claims without a committed evaluation report tying them to a dataset and model version.
4. **Upload validation:** the backend has no file-extension/MIME validation, decoded-image check, upload-size limit, or exception-to-JSON handler. Invalid image bytes can cause a server error.
5. **Empty/partial model availability:** single-model selection reports unavailable models, but ensemble inference does not explicitly reject an empty model set and its label still says “Both Models” if only one model loaded.
6. **No database migrations:** schema evolution can require manual database recreation or alteration. The legacy `role` column is currently retained with a fixed `user` default for compatibility.
7. **Ignored persistence failures:** an image/heatmap save or database insert can fail while the route still returns apparent success.
8. **Generated-file lifecycle:** originals and heatmaps are publicly served and never deleted, creating privacy, storage, and retention concerns.
9. **Security hardening:** development secrets, debug mode, no CSRF protection, no login throttling, and state-changing logout via GET are unsuitable for production.
10. **Training/inference drift:** inference uses crop/CLAHE/blur while the committed training script only rescales, and its validation directory/output filenames do not align with helper/config paths.
11. **No automated tests:** there are no unit, integration, route, model-contract, or preprocessing tests.
12. **Frontend dependency/CDN coupling:** styling and charts are not self-contained.

## 15. Practical runbook

For the current modular application on the intended macOS/Python 3.10 setup:

```bash
python3.10 -m venv venv_tf
source venv_tf/bin/activate
pip install -r requirements.txt
python app1.py
```

Then open `http://127.0.0.1:5000` and use the seeded account. Both model files must remain in the project root. On first startup, the application creates `static/`, `instance/predictions.db`, the database tables, and the default user.

For production, the app needs a production WSGI server, an environment-provided secret, disabled debug mode, upload/privacy controls, durable managed storage, migrations, and a decision on whether model loading occurs per worker or in a dedicated inference service.

## 16. Validation performed for this understanding

- Inventoried all application-owned Python, HTML, configuration, artifact, and documentation files while excluding virtual-environment package internals from functional analysis.
- Compiled all project Python modules successfully with the included Python environment.
- Instantiated the modular Flask app.
- Confirmed creation of the `users` and `predictions` tables.
- Confirmed default-account seeding.
- Confirmed DenseNet201 and MobileNetV2 both load from the bundled artifacts via weights-only fallback.
- Confirmed registration of the application/static routes shown above.

No real retinal image or labeled test dataset is included, so prediction quality, claimed accuracy, heatmap medical validity, and end-to-end inference output were not independently evaluated.
