"""Serve the annotation page and keep labels in the project folder."""

import argparse
import csv
import json
import math
import mimetypes
import tempfile
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


def read_index(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["sample_id"]: row for row in csv.DictReader(handle)}


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def validate_annotation(data, row):
    if not isinstance(data, dict):
        raise ValueError("Invalid annotation.")
    decision, note = data.get("decision"), data.get("note")
    regions, points = data.get("regions"), data.get("points")
    if decision not in ("draft", "crack", "empty", "review") or not isinstance(note, str) or len(note) > 500:
        raise ValueError("Invalid decision or note.")
    if not isinstance(regions, list) or len(regions) > 100 or not isinstance(points, list):
        raise ValueError("Invalid drawing.")
    width, height = int(row["width"]), int(row["height"])
    for polygon in [*regions, points]:
        if not isinstance(polygon, list) or len(polygon) > 2000:
            raise ValueError("Invalid polygon.")
        for point in polygon:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Invalid point.")
            for value, limit in zip(point, (width, height)):
                if type(value) not in (int, float) or not (0 <= value < limit) or not math.isfinite(value):
                    raise ValueError("Point lies outside the frame.")
    for polygon in regions:
        if len(polygon) < 3:
            raise ValueError("A region needs three or more points.")
        area2 = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]))
        if abs(area2) < 2:
            raise ValueError("A region needs to enclose an area.")
    if decision == "crack" and (not regions or points):
        raise ValueError("Close at least one region before confirming a crack.")
    if decision == "empty" and (regions or points):
        raise ValueError("Clear the drawing before confirming no visible crack.")
    return {"decision": decision, "note": note.strip(), "regions": regions, "points": points}


class AnnotationServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, store, root=ROOT, frames_root=None, index_path=None, manual_only=False):
        super().__init__(("127.0.0.1", port), AnnotationHandler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.authority = f"127.0.0.1:{self.server_port}"
        self.index = read_index(index_path or root / "frame_index.csv")
        self.static = {name: root / name for name in ("annotate.html", "frames.js", "review.js")}
        self.static.update({row["image"]: (frames_root or root) / row["image"] for row in self.index.values()})
        self.static.update({file.relative_to(root).as_posix(): file for file in (root / "practice").glob("*.png")})
        self.manual_only = manual_only
        self.proposals = None if manual_only else root / "suggestions.json"
        self.store = store
        self.lock = Lock()
        state_path = self.store / "working.json"
        self.state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {
            "frames": {}, "revision": 0, "submitted_revision": None
        }


class AnnotationHandler(BaseHTTPRequestHandler):
    def reply(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def json_reply(self, status, data):
        self.reply(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def check_request(self, write=False):
        if self.headers.get("Host") != self.server.authority or (
            write and self.headers.get("Origin") != self.server.origin
        ):
            self.json_reply(HTTPStatus.FORBIDDEN, {"error": "Open the local annotation URL."})
            return False
        return True

    def do_GET(self):
        if not self.check_request():
            return
        path = urlsplit(self.path).path
        if path == "/api/state":
            with self.server.lock:
                self.json_reply(HTTPStatus.OK, {**self.server.state, "manual_only": self.server.manual_only})
            return
        if path == "/api/proposals" and self.server.proposals is not None and self.server.proposals.is_file():
            self.reply(HTTPStatus.OK, self.server.proposals.read_bytes(), "application/json; charset=utf-8")
            return
        if path == "/api/index":
            self.json_reply(HTTPStatus.OK, list(self.server.index.values()))
            return
        relative = "annotate.html" if path == "/" else path.lstrip("/")
        if relative not in self.server.static:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        target = self.server.static[relative]
        if not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(target.name)
        self.reply(HTTPStatus.OK, target.read_bytes(), mime or "application/octet-stream")

    def do_POST(self):
        if not self.check_request(write=True):
            return
        path = urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 1_000_000:
                raise ValueError("Invalid request.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Invalid request.")
            with self.server.lock:
                if path == "/api/finish":
                    result = self.submit_review(data)
                elif path.startswith("/api/frames/"):
                    result = self.save(path.removeprefix("/api/frames/"), data)
                else:
                    self.json_reply(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint."})
                    return
            self.json_reply(HTTPStatus.OK, result)
        except (ValueError, KeyError, UnicodeError) as error:
            self.json_reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except OSError:
            self.json_reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Could not write to the project folder."})

    def save(self, sample_id, data):
        if sample_id not in self.server.index:
            raise ValueError("Unknown frame.")
        state = self.server.state
        prior = state["frames"].get(sample_id, {})
        if data.get("revision") != prior.get("revision", 0):
            raise ValueError("This frame changed in another tab. Reload to see the saved version.")
        record = validate_annotation(data, self.server.index[sample_id])
        record["revision"] = prior.get("revision", 0) + 1
        updated = {**state, "frames": {**state["frames"], sample_id: record}, "revision": state["revision"] + 1}
        atomic_json(self.server.store / "working.json", updated)
        self.server.state = updated
        return {"frame": record, "revision": updated["revision"]}

    def submit_review(self, data):
        state = self.server.state
        if data.get("revision") != state["revision"]:
            raise ValueError("Annotations changed in another tab. Reload before finishing.")
        decisions = {key: value for key, value in state["frames"].items() if value["decision"] != "draft"}
        if self.server.manual_only and decisions.keys() != self.server.index.keys():
            raise ValueError("Give each frame a decision before finishing.")
        if not decisions:
            raise ValueError("Confirm at least one frame before finishing.")
        submitted = {"revision": state["revision"], "submitted_at": datetime.now(timezone.utc).isoformat(),
                     "frames": decisions}
        atomic_json(self.server.store / "submitted.json", submitted)
        updated = {**state, "submitted_revision": state["revision"]}
        atomic_json(self.server.store / "working.json", updated)
        self.server.state = updated
        return {"submitted_revision": updated["submitted_revision"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--store", type=Path, default=ROOT / "annotation_store")
    args = parser.parse_args()
    with AnnotationServer(args.port, args.store) as server:
        print(server.origin, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
