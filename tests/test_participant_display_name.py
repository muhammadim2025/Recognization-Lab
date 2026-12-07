from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from api import recognition
from api.index import app


class _Classifier:
    def __init__(self, predicted_class: int) -> None:
        self.predicted_class = predicted_class

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.array([self.predicted_class])


class _LabelEncoder:
    classes_ = np.array(["class-a", "class-b", "class-c"])

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return self.classes_[values]


class ParticipantDisplayNameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()
        recognition._approved_participant_names.cache_clear()

    def tearDown(self) -> None:
        recognition._approved_participant_names.cache_clear()

    def _recognize_prediction(
        self, predicted_class: int, approved_names: dict[str, str]
    ) -> dict:
        face = SimpleNamespace(embedding=np.zeros(512, dtype=np.float32))
        analyzer = SimpleNamespace(get=lambda image: [face])
        classifier = _Classifier(predicted_class)
        encoder = _LabelEncoder()
        image_data_url = "data:image/jpeg;base64,aW1hZ2U="

        with (
            patch.dict(
                os.environ,
                {
                    "APPROVED_PARTICIPANT_DISPLAY_NAMES": json.dumps(approved_names),
                },
            ),
            patch.object(recognition, "_decode_image", return_value=np.zeros((1, 1, 3))),
            patch.object(recognition, "get_face_analyzer", return_value=analyzer),
            patch.object(
                recognition,
                "load_classifier_and_encoder",
                return_value=(classifier, encoder),
            ),
        ):
            response = self.client.post(
                "/api/recognize",
                json={"consent": True, "image": image_data_url},
            )
        self.assertEqual(response.status_code, 200)
        return response.get_json()["prediction"]

    def test_returns_approved_name_for_the_predicted_encoder_class(self) -> None:
        prediction = self._recognize_prediction(
            1,
            {
                "class-a": "Not the predicted participant",
                "class-b": "Approved display name",
            },
        )

        self.assertEqual(
            prediction,
            {
                "participant_id": "P-002",
                "participant_name": "Approved display name",
            },
        )

    def test_unapproved_or_unresolved_names_fall_back_to_participant_id(self) -> None:
        unapproved = self._recognize_prediction(2, {"class-a": "Approved display name"})
        unresolved = self._recognize_prediction(
            1, {"different-class": "Unmatched display name"}
        )

        self.assertEqual(unapproved, {"participant_id": "P-003"})
        self.assertEqual(unresolved, {"participant_id": "P-002"})

    def test_no_face_and_invalid_image_responses_are_preserved(self) -> None:
        analyzer = SimpleNamespace(get=lambda image: [])
        with (
            patch.object(recognition, "_decode_image", return_value=np.zeros((1, 1, 3))),
            patch.object(recognition, "get_face_analyzer", return_value=analyzer),
            patch.object(recognition, "load_classifier_and_encoder") as load_models,
        ):
            no_face = self.client.post(
                "/api/recognize",
                json={"consent": True, "image": "data:image/jpeg;base64,aW1hZ2U="},
            )
        self.assertEqual(no_face.status_code, 200)
        self.assertEqual(no_face.get_json()["status"], "no_face")
        load_models.assert_not_called()

        invalid_image = self.client.post(
            "/api/recognize",
            json={"consent": True, "image": "not-a-data-url"},
        )
        self.assertEqual(invalid_image.status_code, 400)
        self.assertEqual(invalid_image.get_json()["error"]["code"], "invalid_image_format")

    def test_health_endpoint_and_existing_session_controls_remain_available(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["ok"], True)

        html = (Path(__file__).resolve().parents[1] / "public" / "index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn('id="start-camera"', html)
        self.assertIn('id="capture-face"', html)
        self.assertIn('id="end-session"', html)

        script = (
            Path(__file__).resolve().parents[1] / "public" / "js" / "script.js"
        ).read_text(encoding="utf-8")
        self.assertIn("navigator.mediaDevices.getUserMedia", script)
        self.assertIn('captureButton.addEventListener("click", captureFace)', script)
        self.assertIn('endSessionButton.addEventListener("click"', script)
        self.assertIn("JSON.stringify({ consent: true, image: imageDataUrl })", script)


if __name__ == "__main__":
    unittest.main()
