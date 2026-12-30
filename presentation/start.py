"""מריץ את המצגות מהמחשב: python presentation/start.py

פותח את המצגת הנוכחית בדפדפן. צריך שרת ולא לחיצה כפולה על הקובץ, כי האפליקציה טוענת data.json.
השרת של פייתון (http.server) לא תומך בקפיצה בתוך סרטון, והשקופיות של הדלת צריכות את זה. לכן יש כאן Range.
python start.py archive/dots פותח גרסה מהארכיון.   PORT=9000 משנה את הפורט.
"""
import os, re, sys, threading, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mp4": "video/mp4",
                      ".svg": "image/svg+xml", ".webp": "image/webp", ".woff2": "font/woff2", ".json": "application/json"}

    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(HERE), **k)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        path = Path(self.translate_path(self.path))
        if not m or not path.is_file():
            return super().do_GET()
        size = path.stat().st_size
        a, b = int(m[1]), min(int(m[2] or size - 1), size - 1)
        if a >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            return self.end_headers()
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.send_header("Content-Length", str(b - a + 1))
        self.end_headers()
        with path.open("rb") as f:
            f.seek(a)
            left = b - a + 1
            try:
                while left > 0 and (chunk := f.read(min(65536, left))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionError):
                pass

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    deck = (sys.argv[1] if len(sys.argv) > 1 else "deck").strip("/\\").replace("\\", "/")
    if not (HERE / deck / "index.html").exists():
        sys.exit(f"אין מצגת בתיקייה {deck}")
    port = int(os.environ.get("PORT", 8000))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/{deck}/index.html"
    print(f"{url}\nלעצירה: Ctrl+C")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
