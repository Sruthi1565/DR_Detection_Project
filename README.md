# DR Detection Project

A Flask-based web application for Diabetic Retinopathy (DR) detection using deep learning models.

## Features

- User authentication and personal accounts
- Retinal image upload and prediction
- Multiple deep learning models:
  - DenseNet201
  - MobileNetV2
- Prediction history tracking
- Personal profile and scan analytics
- Heatmap generation for model explainability
- RAG-based educational assistant with cited medical references

---

## Project Structure

```
DR_Detection_Project/
│
├── app1.py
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
python app1.py
```

The application will start on:

```
http://127.0.0.1:5000
```

### Enable cross-platform LLM-generated explanations

The assistant retrieves relevant passages from its local curated knowledge base,
then sends only those passages, the question, and the structured scan result to a
hosted LLM. It does not send the retinal image, username, or email.

The default `hosted` provider works with services that expose an OpenAI-compatible
chat-completions endpoint. Create an API key with your chosen provider and set its
base API URL and model name.

macOS/Linux:

```bash
export LLM_PROVIDER=hosted
export LLM_API_URL=https://your-provider.example/v1
export LLM_API_KEY=replace-with-your-api-key
export LLM_MODEL=replace-with-provider-model-name
export LLM_TIMEOUT=60
python app1.py
```

Windows PowerShell:

```powershell
$env:LLM_PROVIDER="hosted"
$env:LLM_API_URL="https://your-provider.example/v1"
$env:LLM_API_KEY="replace-with-your-api-key"
$env:LLM_MODEL="replace-with-provider-model-name"
$env:LLM_TIMEOUT="60"
python app1.py
```

Do not place API keys directly in `config.py` or commit them to Git. When the API
configuration or service is unavailable, the assistant clearly falls back to
retrieved reference text without LLM summarization.

Ollama is still supported as an optional local provider:

```bash
export LLM_PROVIDER=ollama
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=llama3.2:3b
python app1.py
```

The retinal classification models are not retrained or modified by either option.

The knowledge base is stored in `rag/knowledge_base.json`. Only reviewed,
authoritative medical material should be added. Generated answers are educational
screening explanations and are not medical diagnoses or treatment recommendations.

### Semantic RAG retrieval

Retrieval combines three signals:

- semantic similarity from `sentence-transformers/all-MiniLM-L6-v2`;
- TF-IDF keyword similarity;
- metadata relevance to the predicted DR stage.

The pretrained embedding model is downloaded and cached automatically on the first
assistant request. It generates text embeddings only; it does not train or modify
the retinal classifiers. If the package or model is unavailable, the assistant
continues with keyword and stage-aware retrieval and labels the response as a
fallback.

Optional settings:

```bash
export RAG_SEMANTIC_ENABLED=true
export RAG_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
export RAG_MIN_SCORE=0.10
export RAG_TOP_K=3
```

Set `RAG_SEMANTIC_ENABLED=false` to avoid loading the embedding model.

---

## Default Account

The application automatically creates a default account when the database is empty.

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
