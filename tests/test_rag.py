import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from flask import Flask

from database.db import db
from database.models import Prediction, User
from rag.llm_service import generate_with_hosted_api
from rag.retriever import KnowledgeRetriever
from routes.assistant import assistant_bp


class RetrieverTests(unittest.TestCase):
    def test_search_returns_ranked_sources(self):
        results = KnowledgeRetriever(enable_semantic=False).search(
            "What are the stages of diabetic retinopathy?", top_k=3
        )
        self.assertEqual(len(results), 3)
        self.assertTrue(all("source" in result for result in results))
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])

    def test_semantic_similarity_finds_related_meaning_without_shared_keywords(self):
        documents = [
            {
                "id": "vision-loss",
                "title": "Retinal damage",
                "source": "Test source",
                "url": "https://example.test/vision",
                "text": "The condition can result in loss of vision.",
                "stages": ["all"],
            },
            {
                "id": "unrelated",
                "title": "Nutrition",
                "source": "Test source",
                "url": "https://example.test/nutrition",
                "text": "A balanced meal contains several food groups.",
                "stages": ["all"],
            },
        ]

        class FakeSemanticModel:
            def encode(self, texts, **_kwargs):
                vectors = []
                for text in texts:
                    lowered = text.lower()
                    if "vision" in lowered or "blind" in lowered:
                        vectors.append([1.0, 0.0])
                    else:
                        vectors.append([0.0, 1.0])
                return np.asarray(vectors, dtype=np.float32)

        handle = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=False
        )
        try:
            json.dump(documents, handle)
            handle.close()
            retriever = KnowledgeRetriever(
                knowledge_path=handle.name,
                semantic_model=FakeSemanticModel(),
            )
            results = retriever.search("Could this make me blind?", top_k=1)
            self.assertEqual(results[0]["id"], "vision-loss")
            self.assertEqual(results[0]["retrieval_mode"], "hybrid")
            self.assertGreater(results[0]["semantic_score"], 0.9)
        finally:
            if not handle.closed:
                handle.close()
            os.unlink(handle.name)

    def test_stage_metadata_boosts_relevant_document(self):
        results = KnowledgeRetriever(enable_semantic=False).search(
            "Explain the result",
            top_k=3,
            stage="4_proliferative",
            min_score=0.01,
        )
        self.assertIn(
            "4_proliferative",
            results[0].get("stages", []),
        )


class HostedLLMClientTests(unittest.TestCase):
    @patch("rag.llm_service.requests.post")
    def test_calls_compatible_chat_completions_endpoint(self, mock_post):
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"content": "Grounded answer [1]."}}]
        }
        answer = generate_with_hosted_api(
            prompt="Reference and question",
            api_url="https://llm.example/v1",
            api_key="test-key",
            model="test-model",
            timeout=10,
        )
        self.assertEqual(answer, "Grounded answer [1].")
        call = mock_post.call_args
        self.assertEqual(call.args[0], "https://llm.example/v1/chat/completions")
        self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer test-key")

    def test_requires_api_key(self):
        with self.assertRaisesRegex(ValueError, "LLM_API_KEY"):
            generate_with_hosted_api(
                prompt="Question",
                api_url="https://llm.example/v1",
                api_key="",
                model="test-model",
                timeout=10,
            )


class AssistantRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.config.update(
            TESTING=True,
            SECRET_KEY="test-only",
            SQLALCHEMY_DATABASE_URI="sqlite:///:memory:",
            SQLALCHEMY_TRACK_MODIFICATIONS=False,
            RAG_TOP_K=2,
            RAG_SEMANTIC_ENABLED=False,
            RAG_EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2",
            RAG_MIN_SCORE=0.10,
            LLM_PROVIDER="hosted",
            LLM_API_URL="https://llm.example/v1",
            LLM_API_KEY="test-key",
            LLM_MODEL="test-model",
            LLM_TIMEOUT=10,
            OLLAMA_BASE_URL="http://127.0.0.1:11434",
            OLLAMA_MODEL="test-model",
            OLLAMA_TIMEOUT=1,
        )
        db.init_app(self.app)
        self.app.register_blueprint(assistant_bp)

        with self.app.app_context():
            db.create_all()
            user = User(
                username="alice",
                full_name="Alice Example",
                email="alice@example.com",
            )
            user.set_password("not-used")
            other_user = User(
                username="bob",
                full_name="Bob Example",
                email="bob@example.com",
            )
            other_user.set_password("not-used")
            db.session.add_all([user, other_user])
            db.session.flush()
            own_prediction = Prediction(
                username="alice",
                image_filename="scan.png",
                result="2_moderate",
                confidence=72.5,
                original_path="/static/original.png",
                heatmap_path="/static/heatmap.png",
                model_used="DenseNet201",
            )
            other_prediction = Prediction(
                username="bob",
                image_filename="other.png",
                result="1_mild",
                confidence=80.0,
                original_path="/static/other.png",
                heatmap_path="/static/other-heatmap.png",
                model_used="MobileNetV2",
            )
            db.session.add_all([own_prediction, other_prediction])
            db.session.commit()
            self.own_prediction_id = own_prediction.id
            self.other_prediction_id = other_prediction.id

        self.client = self.app.test_client()
        with self.client.session_transaction() as flask_session:
            flask_session["logged_in"] = True
            flask_session["username"] = "alice"

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()

    @patch("rag.service.generate_with_hosted_api", return_value="Grounded answer [1].")
    def test_answer_uses_owned_scan_and_returns_sources(self, _mock_generate):
        response = self.client.post(
            "/assistant",
            json={
                "question": "What does this stage mean?",
                "prediction_id": self.own_prediction_id,
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["mode"], "hosted")
        self.assertEqual(payload["answer"], "Grounded answer [1].")
        self.assertEqual(len(payload["sources"]), 2)
        self.assertEqual(payload["retrieval_mode"], "keyword_fallback")

    def test_cannot_access_another_users_scan(self):
        response = self.client.post(
            "/assistant",
            json={
                "question": "Explain this result.",
                "prediction_id": self.other_prediction_id,
            },
        )
        self.assertEqual(response.status_code, 404)

    def test_rejects_empty_question(self):
        response = self.client.post("/assistant", json={"question": " "})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
