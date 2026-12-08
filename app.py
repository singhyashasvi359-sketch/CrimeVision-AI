"""CrimeVision AI web server and REST API. Run: python app.py"""
import hashlib
import hmac
import mimetypes
import os
import uuid
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory

from crimevision import audio, chat, config, fusion, image, report, video
from crimevision.db import Database
from crimevision.detection import build_detector

KINDS = {
    "image": {".jpg", ".jpeg", ".png", ".bmp", ".webp"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".webm"},
    "audio": {".wav", ".mp3", ".m4a", ".ogg", ".flac"},
    "transcript": {".txt"},
}


def create_app(overrides=None, detector=None, transcriber=None):
    config.load_env_file()
    settings = {**config.settings(), **(overrides or {})}
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings["MAX_UPLOAD_MB"] * 1024 * 1024
    data_dir = Path(settings["DATA_DIR"]).resolve()
    uploads = data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    db = Database(data_dir / "crimevision.db")
    detector = detector or build_detector(settings)

    def error(message, status=400):
        return jsonify({"error": message}), status

    def case_or_404(case_id):
        return db.case(case_id) or abort(404)

    @app.before_request
    def guard():
        # Local mode: refuse other host names (DNS rebinding protection).
        if settings["HOST"] in ("127.0.0.1", "localhost") and \
                request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
            return error("Open the app at http://127.0.0.1", 403)
        password = settings["APP_PASSWORD"]
        if password and request.path != "/api/health":
            auth = request.authorization
            if not auth or not hmac.compare_digest((auth.password or "").encode(), password.encode()):
                return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="CrimeVision"'})
        # A custom header blocks cross-site form posts to the API.
        if request.method in ("POST", "DELETE") and request.headers.get("X-CrimeVision") != "1":
            return error("Missing X-CrimeVision: 1 header.", 403)

    @app.errorhandler(404)
    def not_found(_):
        return error("Not found.", 404)

    @app.errorhandler(413)
    def too_large(_):
        return error(f"File is larger than {settings['MAX_UPLOAD_MB']} MB.", 413)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "detector": detector.available,
                        "speech_to_text": bool(transcriber) or audio.whisper_available(),
                        "llm": bool(settings["GEMINI_API_KEY"])})

    @app.get("/api/cases")
    def list_cases():
        return jsonify(db.cases())

    @app.post("/api/cases")
    def create_case():
        data = request.get_json(silent=True) or {}
        title = str(data.get("title", "")).strip()
        if not title:
            return error("Case title is required.")
        case_id = db.create_case(title[:200], str(data.get("description", ""))[:2000])
        return jsonify(db.case(case_id)), 201

    @app.get("/api/cases/<int:case_id>")
    def get_case(case_id):
        case = case_or_404(case_id)
        evidence = db.evidence(case_id)
        return jsonify({"case": case, "evidence": evidence, "chat": db.chat(case_id),
                        **fusion.fuse(evidence)})

    @app.delete("/api/cases/<int:case_id>")
    def delete_case(case_id):
        case_or_404(case_id)
        for item in db.evidence(case_id):
            for name in (item["stored_name"], item["analysis"].get("annotated")):
                if name:
                    (uploads / name).unlink(missing_ok=True)
        db.delete_case(case_id)
        return jsonify({"deleted": case_id})

    @app.post("/api/cases/<int:case_id>/evidence")
    def add_evidence(case_id):
        case_or_404(case_id)
        recorded_at = request.form.get("recorded_at", "").strip()
        if recorded_at and not fusion.parse_time(recorded_at):
            return error("Recorded time must look like 2026-12-08T21:15.")
        upload = request.files.get("file")
        if upload and upload.filename:
            filename = upload.filename.replace("\\", "/").split("/")[-1][-150:]
            suffix = Path(filename).suffix.lower()
            kind = next((k for k, exts in KINDS.items() if suffix in exts), None)
            if not kind:
                return error(f"Unsupported file type '{suffix}'.")
            content = upload.read()
        else:
            text = request.form.get("transcript", "").strip()
            if not text:
                return error("Choose a file or paste a statement.")
            filename, suffix, kind = "typed-statement.txt", ".txt", "transcript"
            content = text.encode()

        stem = uuid.uuid4().hex
        stored = uploads / (stem + suffix)
        stored.write_bytes(content)
        annotated = uploads / (stem + "_annotated.jpg")
        try:
            if kind == "image":
                analysis = image.analyze_image(stored, detector, annotated)
            elif kind == "video":
                analysis = video.analyze_video(stored, detector, annotated)
                try:  # soundtrack, if any
                    sound = audio.analyze_audio(stored, settings["WHISPER_MODEL"], transcriber)
                except Exception:
                    app.logger.warning("Soundtrack analysis failed", exc_info=True)
                    analysis["warnings"].append(
                        "No soundtrack was analysed (none found, or it could not be read).")
                else:
                    analysis["events"] += sound["events"]
                    analysis["transcript"] = sound["transcript"]
                    analysis["entities"] = sound["entities"]
                    analysis["warnings"] += sound["warnings"]
            elif kind == "audio":
                analysis = audio.analyze_audio(stored, settings["WHISPER_MODEL"], transcriber)
            else:
                segments = audio.parse_transcript(content.decode("utf-8", errors="replace"))
                if not segments:
                    raise ValueError("The statement is empty.")
                analysis = audio.build_statement_result(segments, "text")
        except ValueError as exc:
            stored.unlink(missing_ok=True)
            return error(str(exc))
        except Exception:
            stored.unlink(missing_ok=True)
            app.logger.exception("Analysis failed")
            return error("Analysis failed. See the server terminal for details.", 500)

        evidence_id = db.add_evidence(case_id, kind, filename, stored.name,
                                      hashlib.sha256(content).hexdigest(), len(content),
                                      recorded_at, analysis)
        return jsonify({"id": evidence_id, "kind": kind, "analysis": analysis}), 201

    @app.get("/api/cases/<int:case_id>/evidence/<int:evidence_id>/preview")
    def preview(case_id, evidence_id):
        item = next((e for e in db.evidence(case_id) if e["id"] == evidence_id), None)
        if not item or not item["analysis"].get("annotated"):
            abort(404)
        return send_from_directory(uploads, item["analysis"]["annotated"],
                                   mimetype=mimetypes.types_map[".jpg"])

    @app.post("/api/cases/<int:case_id>/chat")
    def ask(case_id):
        case = case_or_404(case_id)
        question = str((request.get_json(silent=True) or {}).get("question", "")).strip()[:2000]
        if not question:
            return error("Type a question.")
        evidence, history = db.evidence(case_id), db.chat(case_id)
        reply, engine = chat.answer(question, case, evidence, fusion.fuse(evidence), history, settings)
        db.add_chat(case_id, "user", question)
        db.add_chat(case_id, "assistant", reply, engine)
        return jsonify({"answer": reply, "engine": engine})

    @app.get("/api/cases/<int:case_id>/report")
    def pdf(case_id):
        case = case_or_404(case_id)
        evidence = db.evidence(case_id)
        db.log(case_id, "report_generated", "PDF")
        content = report.build_report(case, evidence, fusion.fuse(evidence), db.audit(case_id), uploads)
        return Response(content, mimetype="application/pdf", headers={
            "Content-Disposition": f"attachment; filename=crimevision-case-{case_id}.pdf"})

    return app


if __name__ == "__main__":
    config.load_env_file()
    host = os.environ.get("CV_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"CrimeVision AI: http://127.0.0.1:{port}")
    create_app().run(host=host, port=port)
