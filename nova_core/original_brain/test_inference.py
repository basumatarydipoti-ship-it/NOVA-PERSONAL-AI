"""Tests for checkpoint-backed NOVA inference and its HTTP API."""
import tempfile
import unittest
from pathlib import Path

import torch
from unittest.mock import patch
from fastapi.testclient import TestClient

from .api import create_app
from .inference import InferenceEngine
from .model import ModelConfig, NovaLanguageModel


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.checkpoint = Path(self.temp.name) / "tiny.pt"
        config = ModelConfig(max_sequence_length=32, width=16, layers=1, heads=2, dropout=0.0)
        model = NovaLanguageModel(config)
        torch.save(model.checkpoint_payload(), self.checkpoint)

    def tearDown(self):
        self.temp.cleanup()

    def test_engine_loads_checkpoint_and_generates_text(self):
        engine = InferenceEngine(self.checkpoint)
        result = engine.generate("Hi", max_new_tokens=2, top_k=5)
        self.assertIn("text", result)
        self.assertEqual(result["generated_tokens"], 2)
        self.assertTrue(result["model"]["ready"])

    def test_engine_rejects_invalid_generation_arguments(self):
        engine = InferenceEngine(self.checkpoint)
        with self.assertRaises(ValueError):
            engine.generate("hello", max_new_tokens=0)
        with self.assertRaises(ValueError):
            engine.generate("hello", temperature=0)

    def test_api_health_reports_loaded_model(self):
        with TestClient(create_app(self.checkpoint)) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["model_loaded"])

    def test_api_returns_503_without_checkpoint(self):
        with TestClient(create_app(None)) as client:
            response = client.post("/v1/generate", json={"prompt": "Hello"})
        self.assertEqual(response.status_code, 503)

    def test_api_requires_bearer_token_when_configured(self):
        with TestClient(create_app(self.checkpoint, api_token="test-secret")) as client:
            denied = client.post("/v1/generate", json={"prompt": "Hello"})
            allowed = client.post(
                "/v1/generate",
                json={"prompt": "Hello", "max_new_tokens": 1, "top_k": 4},
                headers={"Authorization": "Bearer test-secret"},
            )
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(allowed.status_code, 200)

    def test_api_cognitive_assist_endpoint_uses_runtime_before_generation(self):
        # Keep this an API/orchestration test, not a random untrained-model
        # sampling test: an untrained model may immediately emit EOS.
        generated = {
            "text": "Plan the next step carefully.",
            "generated_tokens": 5,
            "model": {"model": "NOVA Original Brain", "ready": True},
        }
        with patch.object(InferenceEngine, "generate", return_value=generated):
            with TestClient(create_app(self.checkpoint)) as client:
                response = client.post(
                    "/v1/assist",
                    json={
                        "prompt": "Help me plan the next step",
                        "history": [{"role": "assistant", "content": "We built a tokenizer."}],
                        "max_new_tokens": 2,
                        "top_k": 5,
                    },
                )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["intent"], "plan")
        self.assertGreater(len(response.json()["plan"]), 0)
        self.assertIn("text", response.json())

    def test_api_cognitive_assist_requires_loaded_checkpoint(self):
        with TestClient(create_app(None)) as client:
            response = client.post("/v1/assist", json={"prompt": "Hello"})
        self.assertEqual(response.status_code, 503)

    def test_api_rejects_invalid_request(self):
        with TestClient(create_app(self.checkpoint)) as client:
            response = client.post("/v1/generate", json={"prompt": "", "max_new_tokens": 0})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
