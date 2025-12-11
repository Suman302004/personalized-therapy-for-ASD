import pdf_report
from pdf_report import generate_pdf_report

def main():
    child_id = 1

    # Fix database path (override default inside pdf_report)
    pdf_report.fetch_child_info.__defaults__ = ("therapy_progress.db",)
    pdf_report.fetch_progress.__defaults__ = ("therapy_progress.db",)

    # Paths relative to src/
    therapy_plan_path = "../data/therapy_plan_child1.json"
    output_pdf_path = "../therapy_plan_full.pdf"

    print("\nGenerating full therapy plan PDF...")
    generate_pdf_report(
        child_id=child_id,
        therapy_plan_path=therapy_plan_path,
        out_pdf_path=output_pdf_path
    )

    print(f"\n✔ PDF generated successfully: {output_pdf_path}\n")

if __name__ == "__main__":
    main()
