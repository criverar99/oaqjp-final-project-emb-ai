"""Unit tests for the emotion detection application and web endpoint."""

import unittest
from unittest.mock import Mock, patch

from EmotionDetection import emotion_detector
import server


class EmotionDetectorTests(unittest.TestCase):
    """Validate emotion scoring and request error handling."""

    def setUp(self):
        """Create a fresh fake response for each test."""
        self.response = Mock()
        self.response.status_code = 200
        self.response.raise_for_status.return_value = None

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_detects_expected_dominant_emotions(self, post_request):
        """Return the expected dominant emotion for each required statement."""
        statements = (
            ("I am glad this happened", "joy"),
            ("I am really mad about this", "anger"),
            ("I feel disgusted just hearing about this", "disgust"),
            ("I am so sad about this", "sadness"),
            ("I am really afraid that this will happen", "fear"),
        )

        for statement, dominant_emotion in statements:
            scores = {
                emotion: 0.1
                for emotion in ("anger", "disgust", "fear", "joy", "sadness")
            }
            scores[dominant_emotion] = 0.9
            self.response.json.return_value = {
                "emotionPredictions": [{"emotion": scores}]
            }
            post_request.return_value = self.response

            with self.subTest(statement=statement):
                result = emotion_detector(statement)
                self.assertEqual(result["dominant_emotion"], dominant_emotion)

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_sends_expected_payload(self, post_request):
        """Send the text in the Watson NLP request format."""
        scores = {
            emotion: 0.0
            for emotion in ("anger", "disgust", "fear", "joy", "sadness")
        }
        scores["joy"] = 1.0
        self.response.json.return_value = {
            "emotionPredictions": [{"emotion": scores}]
        }
        post_request.return_value = self.response

        emotion_detector("I love this new technology.")

        post_request.assert_called_once_with(
            "https://sn-watson-emotion.labs.skills.network/"
            "v1/watson.runtime.nlp/v1/EmotionPredict",
            headers={
                "grpc-metadata-mm-model-id":
                    "emotion_aggregated-workflow_lang_en_stock"
            },
            json={"raw_document": {"text": "I love this new technology."}},
            timeout=30,
        )

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_returns_none_scores_for_bad_request(self, post_request):
        """Return None for all output values when the service rejects blank text."""
        self.response.status_code = 400
        post_request.return_value = self.response

        self.assertEqual(
            emotion_detector(""),
            {
                "anger": None,
                "disgust": None,
                "fear": None,
                "joy": None,
                "sadness": None,
                "dominant_emotion": None,
            },
        )


class EmotionDetectorRouteTests(unittest.TestCase):
    """Validate the Flask route output for valid and blank submissions."""

    def setUp(self):
        """Create a Flask test client."""
        self.client = server.app.test_client()

    @patch("server.emotion_detector")
    def test_returns_emotion_summary(self, detector):
        """Display emotion scores and the dominant emotion."""
        detector.return_value = {
            "anger": 0.1,
            "disgust": 0.2,
            "fear": 0.3,
            "joy": 0.9,
            "sadness": 0.4,
            "dominant_emotion": "joy",
        }

        response = self.client.get(
            "/emotionDetector?textToAnalyze=I%20am%20happy"
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"'joy': 0.9", response.data)
        self.assertIn(b"dominant emotion is joy.", response.data)

    @patch("server.emotion_detector")
    def test_reports_blank_text(self, detector):
        """Show the requested validation message when text is blank."""
        detector.return_value = {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

        response = self.client.get("/emotionDetector")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_data(as_text=True),
            "Invalid text! Please try again!",
        )


if __name__ == "__main__":
    unittest.main()
