import json
import argparse
from therapy_definitions import THERAPIES


def load_signals(path):
    """Load child emotional/behavioral scores from JSON."""
    with open(path, "r") as f:
        return json.load(f)


def score_therapy(signals, therapy):
    """
    Score each therapy based on:
      – how many focus areas match
      – how severe/low the child's signals are in those areas
    Higher score = higher priority
    """

    score = 0

    for area in therapy["focus"]:
        if area in signals:
            # If signal is high → means issue → therapy more needed
            score += signals[area]

    return score


def recommend_therapies(signals, topk=5):
    """Rank therapies based on signal match."""
    scored = []

    for therapy in THERAPIES:
        t_score = score_therapy(signals, therapy)
        scored.append((therapy["name"], therapy["details"], t_score))

    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:topk]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-id", type=int, required=True)
    parser.add_argument("--signals-json", required=True)
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    signals = load_signals(args.signals_json)

    print(f"\n📊 Loaded signals for child {args.child_id}:")
    print(json.dumps(signals, indent=4))

    ranked = recommend_therapies(signals, args.topk)

    print("\n🔥 Top Recommended Therapies:")
    for i, (name, details, score) in enumerate(ranked, 1):
        print(f"\n{i}. ⭐ {name}  (score = {score:.2f})")
        print("    Why this therapy is recommended:")
        for d in details:
            print(f"    • {d}")

    print("\n🎉 Recommendation complete!\n")


if __name__ == "__main__":
    main()
