"""Emotion detection using the Skills Network Watson NLP service."""

import requests


EMOTION_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp/v1/EmotionPredict"
)
EMOTION_HEADERS = {
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
}
EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")


def emotion_detector(text_to_analyze):
    """Return emotion scores and the dominant emotion for the supplied text."""
    response = requests.post(
        EMOTION_URL,
        headers=EMOTION_HEADERS,
        json={"raw_document": {"text": text_to_analyze}},
        timeout=30,
    )

    if response.status_code == 400:
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    response.raise_for_status()
    scores = response.json()["emotionPredictions"][0]["emotion"]
    emotions = {emotion: scores[emotion] for emotion in EMOTIONS}
    emotions["dominant_emotion"] = max(EMOTIONS, key=emotions.get)
    return emotions
