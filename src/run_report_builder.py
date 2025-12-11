# src/run_report_builder.py
import argparse
import json
import sqlite3
from report_builder import load_therapy_plan, load_progress, build_report

def get_child_name(child_id, db_path="src/therapy_progress.db"):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT name FROM children WHERE id = ?", (child_id,))
    r = c.fetchone()
    conn.close()
    return r[0] if r else None

def main():
    parser = argparse.ArgumentParser(description="Merge therapy plan + progress to a report")
    parser.add_argument("--child-id", type=int, required=True, help="Child ID in DB")
    parser.add_argument("--plan", type=str, required=True, help="Path to therapy plan JSON")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path (optional)")
    parser.add_argument("--db", type=str, default="src/therapy_progress.db", help="DB path (optional)")
    args = parser.parse_args()

    # Validate child
    child_name = get_child_name(args.child_id, db_path=args.db)
    if child_name is None:
        raise SystemExit(f"ERROR: No child with id {args.child_id} found in DB ({args.db}).")

    # Load therapy plan
    try:
        therapy_plan = load_therapy_plan(args.plan)
    except FileNotFoundError:
        raise SystemExit(f"ERROR: therapy plan file not found: {args.plan}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"ERROR: invalid JSON in therapy plan file: {e}")

    # Load progress
    progress = load_progress(args.child_id, db_path=args.db)

    # Build merged report
    report = build_report(child_name, therapy_plan, progress)

    # Save output
    out_path = args.out or f"data/final_report_child{args.child_id}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Print summary
    print("================================")
    print(f"Therapy Progress Report — Child: {child_name} (id={args.child_id})")
    print("================================\n")
    print("Generated on:", report.get("generated_on"))
    print("Overall summary:", report.get("overall_summary", "—"))
    print("\nTherapies included:")
    for t in report.get("therapies", []):
        print(" -", t.get("title", "Unnamed therapy"))

    print(f"\nTotal progress entries: {len(report.get('progress_entries', []))}")
    print(f"\nSaved merged report to: {out_path}")

if __name__ == "__main__":
    main()
