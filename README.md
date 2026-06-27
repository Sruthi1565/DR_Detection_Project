# DR Detection Project

A Flask-based web application for Diabetic Retinopathy (DR) detection using deep learning models.

## Features

- User authentication and role management
- Retinal image upload and prediction
- Multiple deep learning models:
  - DenseNet201
  - MobileNetV2
- Prediction history tracking
- Doctor and patient workflows
- Heatmap generation for model explainability

---

## Project Structure

```
DR_Detection_Project/
│
├── app.py
├── config.py
├── requirements.txt
│
├── database/
├── models/
├── routes/
├── utils/
├── templates/
├── static/
│
├── densenet201_LEGACY_MODEL.h5
├── mobilenetv2_FINAL_ATTEMPT.h5
│
└── data/
```

---

## Prerequisites

- Python 3.10.x
- Git

TensorFlow 2.10 is used in this project and is compatible with Python 3.10.

---

## Setup

### 1. Clone Repository

```bash
git clone https://github.com/<your-username>/DR_Detection_Project.git
cd DR_Detection_Project
```

### 2. Create Virtual Environment

Windows:

```powershell
python -m venv venv_tf
.\venv_tf\Scripts\activate
```

Mac/Linux:

```bash
python3 -m venv venv_tf
source venv_tf/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Application

```bash
python app.py
```

The application will start on:

```
http://127.0.0.1:5000
```

---

## Default Accounts

The application automatically creates default accounts when the database is empty.

### Doctor

```
Username: doctor1
Password: doctor123
```

### User

```
Username: user1
Password: user123
```

---

## Models Used

### DenseNet201

- High accuracy research model
- Stored as:

```
densenet201_LEGACY_MODEL.h5
```

### MobileNetV2

- Lightweight and faster model
- Stored as:

```
mobilenetv2_FINAL_ATTEMPT.h5
```

---

## Database

SQLite database is automatically created on first run:

```
predictions.db
```

---

## Notes

- Virtual environments (`venv/`, `venv_tf/`) are excluded from Git.
- Generated heatmaps are excluded from Git.
- Model files are included so the application can run immediately after cloning.
- If predictions fail, verify that the `.h5` model files exist in the project root.

---

## Technology Stack

- Python 3.10
- Flask
- TensorFlow 2.10
- Keras
- OpenCV
- NumPy
- Pandas
- Scikit-Learn
- SQLAlchemy
- SQLite

---

## License

This project is for educational and research purposes.
