import json
from therapy_plans import plan_from_signals, pretty_print_plan, save_plan

# Load signals from JSON
with open("data/signals_child1.json", "r", encoding="utf8") as f:
    signals = json.load(f)

child_info = {"id": 1, "name": "Child 1", "age": 5}

# Generate plan
plan = plan_from_signals(signals, child_info=child_info, topk=4)

# Print plan
pretty_print_plan(plan)

# Save plan to file
save_path = save_plan(plan, "data/therapy_plan_child1.json")
print(f"\nSaved detailed therapy plan to: {save_path}")
