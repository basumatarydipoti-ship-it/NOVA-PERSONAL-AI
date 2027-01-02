"""HTTP tests for NOVA's persistent replacement-candidate chat endpoint."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

from .api import create_app
from .inference import InferenceEngine
from .model import ModelConfig, NovaLanguageModel


class CandidateApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.checkpoint = root / "tiny.pt"
        model = NovaLanguageModel(
            ModelConfig(max_sequence_length=32, width=16, layers=1, heads=2, dropout=0.0)
        )
        torch.save(model.checkpoint_payload(), self.checkpoint)
        self.state = root / "state"
        self.calls = []

        def fake_generate(engine, prompt, **options):
            self.calls.append(prompt)
            return {
                "text": f"candidate answer {len(self.calls)}",
                "generated_tokens": 3,
                "model": {"model": "NOVA Original Brain", "ready": True},
            }

        self.patch = patch.object(InferenceEngine, "generate", fake_generate)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def test_chat_endpoint_returns_session_and_persists_follow_up_context(self):
        with TestClient(create_app(self.checkpoint, state_directory=self.state)) as client:
            first = client.post("/v1/chat", json={"message": "My project is NOVA"})
            session_id = first.json()["conversation_id"]
            second = client.post(
                "/v1/chat",
                json={"message": "What is my project?", "conversation_id": session_id},
            )
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json()["stored_message_count"], 4)
        self.assertIn("My project is NOVA", self.calls[1])

    def test_chat_history_survives_api_restart(self):
        with TestClient(create_app(self.checkpoint, state_directory=self.state)) as client:
            first = client.post(
                "/v1/chat",
                json={"message": "Persist across restart", "conversation_id": "restart-test"},
            )
            self.assertEqual(first.status_code, 200)
        with TestClient(create_app(self.checkpoint, state_directory=self.state)) as client:
            second = client.post(
                "/v1/chat",
                json={"message": "Continue", "conversation_id": "restart-test"},
            )
        self.assertEqual(second.status_code, 200)
        self.assertIn("Persist across restart", self.calls[-1])

    def test_chat_endpoint_requires_token_when_configured(self):
        with TestClient(create_app(
            self.checkpoint, api_token="candidate-secret", state_directory=self.state
        )) as client:
            denied = client.post("/v1/chat", json={"message": "Hello"})
            allowed = client.post(
                "/v1/chat", json={"message": "Hello"},
                headers={"Authorization": "Bearer candidate-secret"},
            )
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(allowed.status_code, 200)

    def test_chat_endpoint_rejects_invalid_input(self):
        with TestClient(create_app(self.checkpoint, state_directory=self.state)) as client:
            response = client.post("/v1/chat", json={"message": ""})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
