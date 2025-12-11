import pickle
import numpy as np
import sqlite3

# -------------------------
# LOAD ALL AVAILABLE MODELS
# -------------------------

def load_models():
    models = {}

    try:
        models["qchat"] = pickle.load(open("qchat_model.pkl","rb"))
    except: pass

    try:
        models["deap"] = pickle.load(open("models/deap_model.pkl","rb"))
    except: pass

    try:
        models["eeg"] = pickle.load(open("eeg_simple_model.pkl","rb"))
    except: pass

    try:
        models["behavior"] = None  # Deep models load later if required
    except: pass

    return models


# -------------------------
# SIMPLE RULE + AI ENGINE
# -------------------------

def recommend_therapy(emotion=None, engagement=None, eeg_state=None, hr_emotion=None):
    """
    emotion      = predicted emotion from VEE / FER
    engagement   = DAiSEE engagement score (0-3)
    eeg_state    = 0 or 1 from EEG dataset
    hr_emotion   = 0 or 1 from DEAP heart-rate model
    """

    recommendations = []

    # -------------------------
    # 1. Emotion-based therapy
    # -------------------------
    if emotion in ["sad", "fear", "anger"]:
        recommendations.append("Calming music session (5 minutes)")
        recommendations.append("Deep breathing practice (3 cycles)")

    if emotion == "happy":
        recommendations.append("Reward-based positive reinforcement activity")

    if emotion == "neutral":
        recommendations.append("Light social interaction activity")

    # -------------------------
    # 2. Engagement level
    # -------------------------
    if engagement == 0:
        recommendations.append("Take a short break, reduce sensory load")
    elif engagement == 1:
        recommendations.append("Low-intensity activity (color sorting, puzzles)")
    elif engagement == 2:
        recommendations.append("Moderate activity (story reading, simple games)")
    elif engagement == 3:
        recommendations.append("High engagement learning task")

    # -------------------------
    # 3. EEG emotional state
    # -------------------------
    if eeg_state == 0:
        recommendations.append("Relaxation exercise (guided animation)")
    else:
        recommendations.append("Cognitive stimulation game")

    # -------------------------
    # 4. Heart-rate emotional estimation
    # -------------------------
    if hr_emotion == 1:
        recommendations.append("Mindfulness + sensory toy use")
    else:
        recommendations.append("Interactive play session")

    # Final unique recommendations
    final_list = list(dict.fromkeys(recommendations))

    return final_list


# -------------------------
# TEST BLOCK
# -------------------------

if __name__ == "__main__":
    sample = recommend_therapy(
        emotion="sad",
        engagement=1,
        eeg_state=0,
        hr_emotion=1
    )

    print("\n🔥 Sample Therapy Recommendations:")
    for r in sample:
        print(" -", r)
