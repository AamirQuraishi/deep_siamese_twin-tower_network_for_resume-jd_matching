"""Loopback demo for trusted local documents, without document storage."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
from pypdf import PdfReader
from ranking import compare


def extract_pdf(body):
    if not body.startswith(b"%PDF-"):
        raise ValueError
    pdf = PdfReader(BytesIO(body))
    if pdf.is_encrypted or len(pdf.pages) > 8:
        raise ValueError
    text = "\n".join(p.extract_text() or "" for p in pdf.pages).strip()
    if not text or len(text) > 40000:
        raise ValueError
    return text


class Handler(BaseHTTPRequestHandler):
    def send(self, status, result, mime="application/json"):
        body = result if isinstance(result, bytes) else json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.partition("?")[0] in ("/", "/index.html"):
            self.send(200, Path(__file__).with_name("index.html").read_bytes(), "text/html")
        else:
            self.send(404, b'Open <a href="/">Role Notes</a> to compare text.', "text/html")

    def do_POST(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or self.headers.get("Origin") != "http://" + host:
            return self.send(403, {})
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 2_000_000:
                raise ValueError
            body = self.rfile.read(size)
            if self.path == "/pdf":
                result = extract_pdf(body)
            elif self.path == "/rank":
                d = json.loads(body)
                if not isinstance(d["jobs"], list) or any(not isinstance(s, str) or len(s) > 40000
                                                           for s in [d["resume"], *d["jobs"]]):
                    raise ValueError
                result = compare(d["resume"], d["jobs"])
            else:
                return self.send(404, {})
        except Exception:
            return self.send(400, {"error": "Use an unlocked text PDF up to 2 MB and 8 pages." if self.path == "/pdf"
                                   else "Check the text. Include descriptive words in every field, up to 40,000 characters."})
        self.send(200, result)


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 8741), Handler) as server:
        print("Open http://127.0.0.1:8741/", flush=True)
        server.serve_forever()
