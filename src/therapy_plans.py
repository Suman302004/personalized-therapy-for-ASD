"""
src/therapy_plans.py

Generate detailed, human-friendly therapy plans for recommended therapies.

Usage (after saving file):
  - We'll create a tiny runner next to call these functions.
  - This module is dependency-free (only uses built-in modules).

API:
  - generate_plan(recommended, child_info=None, topk=4)
      recommended: list of therapy names OR dict {therapy_name:score}
      child_info: dict e.g. {"id":1, "name":"R Suman", "age":4}
      topk: how many top therapies to include if 'recommended' is a dict

  - save_plan(plan, path)
  - pretty_print_plan(plan, brief=False)
"""

from datetime import date, timedelta
import json
import textwrap

# --- Templates for therapies (detailed plans) ---
# Each therapy has:
#  - short_desc
#  - daily_activities (list)
#  - weekly_goals (list)
#  - materials (list)
#  - progress_metrics (what to measure and how)
#  - parent_homework
#  - therapist_notes
#  - suggested_duration_weeks and frequency per week
TEMPLATES = {
    "CBT": {
        "title": "Cognitive Behavioral Therapy (CBT)",
        "short_desc": "Helps the child identify & manage emotions, reduce anxiety, and learn coping strategies.",
        "daily_activities": [
            "2-5 minute emotion labeling: point to faces / emotion cards and name the feeling.",
            "Simple breathing exercise (3 deep belly breaths) after a strong emotion.",
            "Practice one small coping strategy (e.g., counting to 5 before reacting)."
        ],
        "weekly_goals": [
            "Identify at least 3 different emotions by week end.",
            "Use a coping strategy in 2 real situations this week.",
            "Reduce frequency of high-intensity outbursts by 10% vs baseline."
        ],
        "materials": ["Emotion cards", "calm down jar or bottle", "breathing chart"],
        "progress_metrics": ["# of emotion labels correct / session", "number of coping attempts", "outburst frequency"],
        "parent_homework": ["Reinforce labeling at home (2x/day), praise coping attempts"],
        "therapist_notes": "Keep sessions concrete and visual. Use role-play and social stories for practice.",
        "duration_weeks": 8,
        "frequency_per_week": 1
    },

    "Social Skills Training": {
        "title": "Social Skills Training",
        "short_desc": "Teaches turn-taking, greetings, sharing, requesting, and simple conversation skills.",
        "daily_activities": [
            "1 structured play interaction (5-10 min) practicing turn-taking.",
            "Model a short greeting and encourage child to repeat it twice a day."
        ],
        "weekly_goals": [
            "Complete 3 successful turn-taking exchanges this week.",
            "Initiate a greeting or response in 2 new situations."
        ],
        "materials": ["small toys for turn-taking", "social scripts laminated", "reward stickers"],
        "progress_metrics": ["successful exchanges / session", "initiations per day"],
        "parent_homework": ["Arrange 1 short playdate or sibling practice session", "use social scripts"],
        "therapist_notes": "Keep activities short and fun; use positive reinforcement immediately.",
        "duration_weeks": 10,
        "frequency_per_week": 1
    },

    "ABA": {
        "title": "Applied Behavior Analysis (ABA)",
        "short_desc": "Breaks skills into small steps, uses reinforcement to teach desired behaviors.",
        "daily_activities": [
            "Task analysis: break a target skill into 3 micro-steps and practice each (5–10 repetitions).",
            "Immediate, consistent reinforcement (token / sticker) for success."
        ],
        "weekly_goals": [
            "Master micro-step 1 and 2 of one target skill.",
            "Decrease a specific problematic behavior by 10% using replacement behaviors."
        ],
        "materials": ["tokens/stickers", "visual schedule", "data sheet for each trial"],
        "progress_metrics": ["percent correct on trials", "rate of target behavior per hour"],
        "parent_homework": ["Collect data at home for 5 short trials per day; deliver same reinforcement"],
        "therapist_notes": "Consistency is key. Collect trial-level data and adjust prompt levels.",
        "duration_weeks": 12,
        "frequency_per_week": 3
    },

    "Play Therapy": {
        "title": "Play Therapy",
        "short_desc": "Use play to help the child express feelings, practice social skills, and regulate emotion.",
        "daily_activities": [
            "15 minutes of guided play focusing on expressiveness (puppets, role-play).",
            "One co-play task with adult modeling turn-taking."
        ],
        "weekly_goals": [
            "Demonstrate an increase in spontaneous play acts.",
            "Use at least one word to label emotion during play."
        ],
        "materials": ["puppets, dolls, play kitchen, emotion toys"],
        "progress_metrics": ["length of unprompted play", "emotion labels used in play"],
        "parent_homework": ["Schedule 10-minute play time daily with child, follow child's lead"],
        "therapist_notes": "Follow child's lead; use play to create teachable moments rather than forcing structure.",
        "duration_weeks": 8,
        "frequency_per_week": 1
    },

    "Speech Therapy": {
        "title": "Speech & Language Therapy",
        "short_desc": "Improve expressive/receptive language and pragmatic communication.",
        "daily_activities": [
            "Name-and-point activities (5–10 words, repeated 3 times).",
            "Simple request practice using picture supports."
        ],
        "weekly_goals": [
            "Add 5 new functional words to spontaneous repertoire.",
            "Follow 2-step instructions with minimal prompting."
        ],
        "materials": ["picture cards, communication board, simple books"],
        "progress_metrics": ["new words/week", "percentage of independent requests"],
        "parent_homework": ["Model target words and expand child's phrases"],
        "therapist_notes": "Focus on functional vocabulary first; use visual supports liberally.",
        "duration_weeks": 10,
        "frequency_per_week": 2
    },

    "Occupational Therapy": {
        "title": "Occupational Therapy (OT)",
        "short_desc": "Supports sensory processing, fine motor skills and daily living activities.",
        "daily_activities": [
            "2-minute heavy work or sensory break (push/pull activities).",
            "Fine motor activity (peg board or play-dough) for 5–10 minutes."
        ],
        "weekly_goals": [
            "Tolerate sensory activity for 3 minutes without distress.",
            "Improve pincer/grip accuracy by 20% in structured tasks."
        ],
        "materials": ["sensory bin, therapy putty, squeeze toys, pegs"],
        "progress_metrics": ["sensory tolerance time", "fine motor task accuracy"],
        "parent_homework": ["Provide a daily sensory break; follow OT's home program"],
        "therapist_notes": "Start with child-preferred input and gradually increase tolerance.",
        "duration_weeks": 8,
        "frequency_per_week": 2
    },

    "Music Therapy": {
        "title": "Music Therapy",
        "short_desc": "Use rhythm, song and movement to support communication, engagement and regulation.",
        "daily_activities": [
            "Sing one short call-and-response song (2–3 minutes).",
            "Rhythmic movement to music for 3–5 minutes."
        ],
        "weekly_goals": [
            "Attend to a song for 2 minutes without redirect.",
            "Use a musical cue to calm down in at least 1 instance."
        ],
        "materials": ["simple percussion instruments, playlist of calm/active songs"],
        "progress_metrics": ["attentive minutes per song", "successful use of music to regulate"],
        "parent_homework": ["Sing or play a short song during routines"],
        "therapist_notes": "Rhythm helps predictability — good for transitions.",
        "duration_weeks": 6,
        "frequency_per_week": 1
    },

    "Parent Coaching": {
        "title": "Parent Coaching",
        "short_desc": "Train caregivers to deliver strategies consistently at home.",
        "daily_activities": [
            "Spend 10 minutes practicing the day's strategy with therapist observation (or video)."
        ],
        "weekly_goals": [
            "Caregiver demonstrates 3 strategies with fidelity.",
            "Caregiver logs daily practice for 7 days."
        ],
        "materials": ["handouts, short video demos, checklist"],
        "progress_metrics": ["caregiver fidelity score", "practice logs submitted"],
        "parent_homework": ["Implement and log strategies daily"],
        "therapist_notes": "Model, practice, and provide feedback. Coaching multiplies progress.",
        "duration_weeks": 8,
        "frequency_per_week": 1
    },

    "Visual Supports": {
        "title": "Visual Supports & Schedules",
        "short_desc": "Use pictures, timers and schedules to improve predictability and reduce anxiety.",
        "daily_activities": [
            "Use a 1-step visual schedule for morning routine.",
            "Use a 30-second timer for transition practice."
        ],
        "weekly_goals": [
            "Complete a 3-step visual routine independently 3 times.",
            "Reduce transition resistance during 2 routine transitions."
        ],
        "materials": ["visual schedule cards, timers, choice board"],
        "progress_metrics": ["independence on visual steps", "transition refusal counts"],
        "parent_homework": ["Use the same visual schedule at home; update weekly"],
        "therapist_notes": "Keep visuals simple and consistent; involve child in choosing icons.",
        "duration_weeks": 6,
        "frequency_per_week": 7
    }
}


# --- Helpers to normalize therapy names and select templates ---
def normalize_name(name):
    """
    Map variant names to canonical template keys.
    Example: "Cognitive Behavioral Therapy" -> "CBT"
    """
    n = name.lower().strip()
    if "cognitive" in n or "cbt" in n:
        return "CBT"
    if "social" in n and "skill" in n:
        return "Social Skills Training"
    if "aba" in n or "applied behavior" in n or "behavior analysis" in n:
        return "ABA"
    if "play" in n:
        return "Play Therapy"
    if "speech" in n or "language" in n:
        return "Speech Therapy"
    if "occupational" in n or "ot" in n:
        return "Occupational Therapy"
    if "music" in n:
        return "Music Therapy"
    if "parent" in n or "coach" in n:
        return "Parent Coaching"
    if "visual" in n or "schedule" in n or "support" in n:
        return "Visual Supports"
    # fallback: try exact capitalization match
    for key in TEMPLATES.keys():
        if key.lower() == n:
            return key
    return None


def pick_topk_from_dict(dct, topk=4):
    """
    dct: {therapy_name: score}
    returns list of therapy names sorted by score descending limited to topk
    """
    if not isinstance(dct, dict):
        return list(dct)[:topk]
    items = sorted(dct.items(), key=lambda kv: kv[1], reverse=True)
    return [k for k, v in items[:topk]]


# --- Main function to build a combined plan ---
def generate_plan(recommended, child_info=None, topk=4):
    """
    recommended: list OR dict (therapy->score)
    child_info: optional dict with id,name,age
    """
    # Normalize recommendations
    if isinstance(recommended, dict):
        rec_list = pick_topk_from_dict(recommended, topk=topk)
    elif isinstance(recommended, (list, tuple)):
        rec_list = list(recommended)[:topk]
    else:
        raise ValueError("recommended must be list or dict")

    # Map to canonical keys and filter templates
    selected = []
    for r in rec_list:
        key = normalize_name(r)
        if key and key in TEMPLATES:
            selected.append(key)
        else:
            # Accept if user passed template key exactly
            if r in TEMPLATES:
                selected.append(r)
            else:
                # skip unknown but log
                selected.append({"unknown": r})

    # Build plan structure
    plan = {
        "child": child_info or {"id": None, "name": "Unknown", "age": None},
        "generated_on": str(date.today()),
        "therapies": [],
        "summary": ""
    }

    lines_summary = []
    for t in selected:
        if isinstance(t, dict) and "unknown" in t:
            plan["therapies"].append({
                "title": f"Unknown therapy: {t['unknown']}",
                "note": "No template available. Please add a custom plan."
            })
            lines_summary.append(f"Unknown: {t['unknown']}")
            continue

        template = TEMPLATES.get(t)
        if not template:
            plan["therapies"].append({
                "title": f"Missing template for {t}",
                "note": "Please update TEMPLATES."
            })
            lines_summary.append(f"Missing: {t}")
            continue

        # Compose therapy plan entry
        entry = {
            "key": t,
            "title": template["title"],
            "short_desc": template["short_desc"],
            "duration_weeks": template.get("duration_weeks"),
            "frequency_per_week": template.get("frequency_per_week"),
            "daily_activities": template["daily_activities"],
            "weekly_goals": template["weekly_goals"],
            "materials": template["materials"],
            "progress_metrics": template["progress_metrics"],
            "parent_homework": template["parent_homework"],
            "therapist_notes": template["therapist_notes"]
        }
        plan["therapies"].append(entry)
        lines_summary.append(f"{template['title']} (dur {entry['duration_weeks']} wks)")

    plan["summary"] = " | ".join(lines_summary)
    plan["notes"] = "This plan is autogenerated and should be reviewed by a clinician."

    return plan


# --- Persistence helpers ---
def save_plan(plan, path):
    """Save plan to JSON file (utf-8)."""
    with open(path, "w", encoding="utf8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
    return path


def pretty_print_plan(plan, brief=False):
    """Print a readable plan to stdout. brief=True prints summary only."""
    header = f"Therapy Plan for: {plan.get('child', {}).get('name','Unknown')} (id={plan.get('child', {}).get('id')})"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header) + "\n")
    print("Generated on:", plan.get("generated_on"))
    print("Summary:", plan.get("summary"))
    print()

    if brief:
        return

    for i, t in enumerate(plan.get("therapies", []), start=1):
        print(f"{i}. {t.get('title')}")
        print("   Short:", t.get("short_desc"))
        print("   Duration (weeks):", t.get("duration_weeks"))
        print("   Frequency / week:", t.get("frequency_per_week"))
        print("   Daily activities:")
        for a in t.get("daily_activities", []):
            print("     -", a)
        print("   Weekly goals:")
        for g in t.get("weekly_goals", []):
            print("     -", g)
        print("   Materials:", ", ".join(t.get("materials", [])))
        print("   Progress metrics:", ", ".join(t.get("progress_metrics", [])))
        print("   Parent homework:")
        for h in t.get("parent_homework", []):
            print("     -", h)
        print("   Therapist notes:")
        for n in textwrap.wrap(t.get("therapist_notes", ""), width=70):
            print("     ", n)
        print()


# --- Example helper: create a simple plan from a signals dict ---
def plan_from_signals(signals, child_info=None, topk=4):
    """
    signals: dict with keys like 'emotion', 'engagement', 'asd_severity', 'attention', 'behavior'
    We'll use a simple heuristic ranking to choose therapies:
      - high emotion -> CBT, Play Therapy
      - low engagement -> Social Skills, Music Therapy
      - high behavior issues or high asd_severity -> ABA, OT
      - communication concerns or low age -> Speech Therapy
    This is intentionally simple and meant to be replaced by a clinical recommender.
    """
    scores = {}
    # base zero
    def add_score(name, val):
        scores[name] = scores.get(name, 0) + val

    emo = float(signals.get("emotion", 0))
    eng = float(signals.get("engagement", 0))
    att = float(signals.get("attention", 0))
    beh = float(signals.get("behavior", 0))
    sev = float(signals.get("asd_severity", 0))

    # heuristics
    if emo > 0.6:
        add_score("CBT", 1.0)
        add_score("Play Therapy", 0.6)
    if eng < 0.4:
        add_score("Social Skills Training", 0.9)
        add_score("Music Therapy", 0.5)
    if beh > 0.6 or sev > 0.6:
        add_score("ABA", 1.0)
        add_score("Occupational Therapy", 0.6)
    if att < 0.4:
        add_score("Speech Therapy", 0.4)
        add_score("Visual Supports", 0.6)
    # always recommend parent coaching in top 3
    add_score("Parent Coaching", 0.5)

    # return plan for topk keys
    top = pick_topk_from_dict(scores, topk=topk)
    return generate_plan(top, child_info=child_info, topk=topk)


# If run directly, show a tiny demo
if __name__ == "__main__":
    example_signals = {"asd_severity": 0.65, "attention": 0.32, "emotion": 0.8, "engagement": 0.25, "behavior": 0.7}
    p = plan_from_signals(example_signals, child_info={"id": 1, "name": "Child 1", "age": 4}, topk=4)
    pretty_print_plan(p)
    save_plan(p, "data/plan_child1.json")
    print("\nSaved plan to data/plan_child1.json")
