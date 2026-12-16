"""Offline checks. No paid requests, running database or local model required."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.update(
    EMBEDDING_API_KEY="offline",
    DATABASE_URL="postgresql+psycopg://localhost/offline_test",
    EMBEDDING_DIMENSIONS="768",
)

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.ai.llm import get_llm
from app.ai.workflow import NO_ANSWER, RequestCategory
from app.db.models import Base, Chunk
from app.main import app
from scripts import index_documents


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        app.dependency_overrides[get_llm] = lambda: self.model
        self.addCleanup(app.dependency_overrides.pop, get_llm)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def classify(self, category):
        self.model.with_structured_output.return_value.invoke.return_value = (
            RequestCategory(category=category)
        )

    @patch("app.ai.workflow.get_context")
    def test_billing_does_not_search_documents(self, search):
        self.classify("billing")
        self.model.invoke.return_value = SimpleNamespace(text="Pro")
        response = self.client.post("/workflow", json={"question": "Який у мене тариф?"})
        self.assertEqual(response.json(), {"category": "billing", "answer": "Pro"})
        search.assert_not_called()
        prompt = self.model.invoke.call_args.args[0][-1][1]
        self.assertIn("Pro", prompt)
        self.assertIn("payments", prompt)
        self.assertNotIn("demo-billing-1", prompt)

    @patch("app.ai.workflow.get_context", return_value="")
    def test_no_matching_document_skips_generation(self, search):
        self.classify("knowledge")
        response = self.client.post("/workflow", json={"question": "Unknown feature?"})
        self.assertEqual(response.json(), {"category": "knowledge", "answer": NO_ANSWER})
        search.assert_called_once()
        self.model.invoke.assert_not_called()

    @patch("app.services.chat.get_context", return_value="")
    def test_no_sources_requires_human_review(self, search):
        result = self.client.post("/ask", json={"question": "Unknown feature?"}).json()
        self.assertTrue(result["needs_human_support"])
        self.assertEqual(result["source_ids"], [])
        self.model.with_structured_output.assert_not_called()

    def test_index_persists_documents_and_skips_unchanged_text(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        sessions = sessionmaker(engine)
        paths = (index_documents.BASE_DIR / "data" / "docs").glob("*.md")
        texts = {path.read_text(encoding="utf-8") for path in paths}
        self.assertTrue(texts)
        with patch.object(index_documents, "SessionLocal", sessions), patch.object(
            index_documents, "embed", return_value=[[0.1] * 768 for _ in texts]
        ) as embed:
            index_documents.main()
            index_documents.main()
            embed.assert_called_once()
        with sessions() as db:
            self.assertCountEqual(db.scalars(select(Chunk.content)).all(), texts)
