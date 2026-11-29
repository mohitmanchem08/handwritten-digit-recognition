"""Serve the local HTML reader and CNN inference API on this computer only."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
from io import BytesIO
import json
from pathlib import Path
import time

from digit_recognition.ocr import annotated_preview, load_digit_model, predict_image


ROOT = Path(__file__).parent
INDEX = ROOT / "web" / "index.html"
PUBLIC_MODEL = ROOT / "results" / "tuning" / "reproducible" / "best_cnn.pt"
PRIVATE_MODEL = ROOT / "data" / "private_digit_model.pt"
MODEL_PATH = PRIVATE_MODEL if PRIVATE_MODEL.exists() else PUBLIC_MODEL
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_model_bundle = None


def get_model():
    global _model_bundle
    if _model_bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("No CNN checkpoint is available.")
        _model_bundle = load_digit_model(MODEL_PATH)
    return _model_bundle


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            self.respond(200, {"ready": MODEL_PATH.exists(), "model": "compact-cnn"})
            return
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = INDEX.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/read":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size <= 0 or size > MAX_UPLOAD_BYTES:
            self.respond(413, {"error": "Choose an image smaller than 10 MB."})
            return
        if not self.headers.get("Content-Type", "").startswith("image/"):
            self.respond(415, {"error": "Upload a PNG or JPEG image."})
            return
        try:
            model, device, checkpoint = get_model()
            started = time.perf_counter()
            gray, boxes, labels, scores, has_plus, alternatives = predict_image(
                self.rfile.read(size), model, device
            )
            elapsed = (time.perf_counter() - started) * 1000
            output = BytesIO()
            annotated_preview(gray, boxes, labels).save(output, format="PNG")
            reading = ("+" if has_plus else "") + "".join(map(str, labels))
            self.respond(200, {
                "reading": reading,
                "digits": labels,
                "scores": scores,
                "alternatives": [[{"digit": digit, "score": score} for digit, score in row]
                                 for row in alternatives],
                "preview": base64.b64encode(output.getvalue()).decode("ascii"),
                "elapsed_ms": round(elapsed, 1),
                "parameters": checkpoint["parameters"],
                "warning": "Several lines or stray marks found; crop one number line." if len(boxes) > 15 else "",
            })
        except (ValueError, OSError, FileNotFoundError) as error:
            self.respond(400, {"error": str(error)})

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Open http://127.0.0.1:8000", flush=True)
    server.serve_forever()
