"""
AI-Powered Automated Answer Evaluation System
-----------------------------------------------
Flask backend exposing:
  GET  /                -> evaluation form (UI)
  POST /evaluate         -> evaluate a single student answer (JSON)
  GET  /history          -> view past evaluations (UI)
  GET  /api/history      -> past evaluations (JSON)
  POST /api/history/clear -> wipe history
  GET  /batch             -> batch CSV upload form (UI)
  POST /batch             -> evaluate a CSV of answers, return scored CSV
  GET  /api/health        -> which similarity engine is active
"""

import csv
import io
import os

from flask import Flask, render_template, request, jsonify, send_file, Response

from evaluator import evaluate_answer, engine_in_use, ensure_nltk_data
from database.db import init_db, save_evaluation, get_history, clear_history

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

DEFAULT_MAX_MARKS = 10.0


@app.before_request
def _startup():
    # Cheap idempotent calls -- fine to run before each request the
    # first time, near-instant afterwards.
    pass


def _bootstrap():
    ensure_nltk_data()
    init_db()


_bootstrap()


@app.route("/")
def index():
    return render_template("index.html", engine=engine_in_use())


@app.route("/evaluate", methods=["POST"])
def evaluate():
    data = request.get_json(silent=True) or request.form
    question = (data.get("question") or "").strip()
    model_answer = (data.get("model_answer") or "").strip()
    student_answer = (data.get("student_answer") or "").strip()
    try:
        max_marks = float(data.get("max_marks") or DEFAULT_MAX_MARKS)
    except ValueError:
        max_marks = DEFAULT_MAX_MARKS

    if not model_answer or not student_answer:
        return jsonify({"error": "Both a model answer and a student answer are required."}), 400

    result = evaluate_answer(question, model_answer, student_answer, max_marks)
    save_evaluation(question, model_answer, student_answer, result)
    return jsonify(result)


@app.route("/history")
def history_page():
    return render_template("history.html")


@app.route("/api/history")
def api_history():
    return jsonify(get_history(limit=100))


@app.route("/api/history/clear", methods=["POST"])
def api_history_clear():
    clear_history()
    return jsonify({"status": "ok"})


@app.route("/batch")
def batch_page():
    return render_template("batch.html")


@app.route("/batch", methods=["POST"])
def batch_evaluate():
    file = request.files.get("csv_file")
    if not file or file.filename == "":
        return jsonify({"error": "Please upload a CSV file."}), 400

    try:
        max_marks = float(request.form.get("max_marks") or DEFAULT_MAX_MARKS)
    except ValueError:
        max_marks = DEFAULT_MAX_MARKS

    stream = io.StringIO(file.stream.read().decode("utf-8-sig"))
    reader = csv.DictReader(stream)

    required_cols = {"question", "model_answer", "student_answer"}
    if not required_cols.issubset({c.strip() for c in (reader.fieldnames or [])}):
        return jsonify({
            "error": f"CSV must contain columns: {', '.join(sorted(required_cols))}"
        }), 400

    output_rows = []
    batch_tag = file.filename
    for row in reader:
        question = (row.get("question") or "").strip()
        model_answer = (row.get("model_answer") or "").strip()
        student_answer = (row.get("student_answer") or "").strip()
        row_max_marks = row.get("max_marks")
        try:
            row_max_marks = float(row_max_marks) if row_max_marks else max_marks
        except ValueError:
            row_max_marks = max_marks

        result = evaluate_answer(question, model_answer, student_answer, row_max_marks)
        save_evaluation(question, model_answer, student_answer, result, batch_tag=batch_tag)

        output_rows.append({
            "question": question,
            "model_answer": model_answer,
            "student_answer": student_answer,
            "semantic_similarity_pct": result["semantic_similarity_pct"],
            "keyword_coverage_pct": result["keyword_coverage_pct"],
            "final_score": result["final_score"],
            "max_marks": result["max_marks"],
            "percentage": result["percentage"],
            "grade_label": result["grade_label"],
            "missing_keywords": "; ".join(result["missing_keywords"]),
        })

    # Build a downloadable CSV of the results
    out = io.StringIO()
    fieldnames = list(output_rows[0].keys()) if output_rows else [
        "question", "model_answer", "student_answer", "semantic_similarity_pct",
        "keyword_coverage_pct", "final_score", "max_marks", "percentage",
        "grade_label", "missing_keywords",
    ]
    writer = csv.DictWriter(out, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(output_rows)

    return Response(
        out.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=evaluation_results.csv"},
    )


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "similarity_engine": engine_in_use()})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
