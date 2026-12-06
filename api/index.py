"""Flask entry point for local use and Vercel's Python runtime."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from api.errors import InputValidationError

# A 3 MiB image becomes roughly 4 MiB after base64 encoding. Leave room for
# the JSON/data-URL wrapper while staying below Vercel's 4.5 MB body limit.
MAX_REQUEST_BYTES = 4 * 1024 * 1024 + 1024
PUBLIC_DIR = Path(__file__).resolve().parents[1] / "public"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
app.config["JSON_SORT_KEYS"] = False


def _error(code: str, message: str, status: int):
    return jsonify({"ok": False, "error": {"code": code, "message": message}}), status


@app.get("/api/health")
@app.get("/health")
def health():
    """Lightweight liveness check; does not load models or process images."""
    return jsonify({"ok": True, "service": "face-recognition-api"})


@app.get("/")
def home():
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.get("/css/<path:asset_name>")
def public_css(asset_name: str):
    return send_from_directory(PUBLIC_DIR / "css", asset_name)


@app.get("/js/<path:asset_name>")
def public_js(asset_name: str):
    return send_from_directory(PUBLIC_DIR / "js", asset_name)


@app.post("/api/recognize")
@app.post("/recognize")
def recognize():
    if not request.is_json:
        return _error("json_required", "Send a JSON request body.", 415)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("invalid_json", "The request body must be a JSON object.", 400)
    if payload.get("consent") is not True:
        return _error("consent_required", "Explicit participant consent is required.", 403)

    image_data_url = payload.get("image")
    if not isinstance(image_data_url, str):
        return _error("image_required", "Provide a base64 image data URL in the 'image' field.", 400)

    try:
        from api.recognition import recognize_data_url

        result = recognize_data_url(image_data_url)
        return jsonify(result), 200
    except InputValidationError as exc:
        return _error(exc.code, exc.message, exc.status_code)
    except Exception:
        # Never log the request body, encoded image, embedding, or participant label.
        app.logger.exception("Recognition request failed")
        return _error(
            "recognition_unavailable",
            "The image could not be processed. Please try again later.",
            500,
        )


@app.errorhandler(HTTPException)
def handle_http_error(exc: HTTPException):
    status = exc.code or 500
    code = "payload_too_large" if status == 413 else "http_error"
    message = "The image request is too large." if status == 413 else exc.description
    return _error(code, message, status)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
