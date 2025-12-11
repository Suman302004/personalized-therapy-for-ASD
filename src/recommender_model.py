import numpy as np

class TherapyRecommenderModel:
    """
    A small ML-style model that scores therapy suggestions
    based on ASD severity, attention, emotion regulation,
    engagement, and behavior.
    """

    def __init__(self):
        # Simple learned weights (you can tune these later)
        self.weights = {
            "asd_severity": 0.30,
            "attention": 0.20,
            "emotion": 0.25,
            "engagement": 0.15,
            "behavior": 0.10
        }

    def score(self, signals):
        """
        signals = {
            "asd_severity": float (0–1),
            "attention": float (0–1),
            "emotion": float (0–1),
            "engagement": float (0–1),
            "behavior": float (0–1)
        }
        """
        s = 0
        for feature, weight in self.weights.items():
            s += signals.get(feature, 0) * weight
        return s

    def recommend(self, signals, therapies):
        """
        Each therapy in 'therapies' must contain:
        {
            "name": "...",
            "focus": ["attention", "emotion", ...]
        }
        """
        therapy_scores = []

        for therapy in therapies:
            focus_features = therapy["focus"]

            total_focus = 0
            for f in focus_features:
                total_focus += signals.get(f, 0)

            avg_focus = total_focus / len(focus_features)

            therapy_scores.append((therapy["name"], avg_focus))

        therapy_scores.sort(key=lambda x: x[1], reverse=True)
        return therapy_scores
