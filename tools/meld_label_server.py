"""Serve the MELD labelling page on localhost and write its answers to disk (stage S4a/S4b).

The page's Save button POSTs the CSV to /save, which writes <folder>/meld_speaker_qc.csv, so no
browser download is involved. Only binds to 127.0.0.1.

Example (from the FER folder):
    python github/tools/meld_label_server.py --folder cache/meld/speaker_qc --port 8765
"""

from __future__ import annotations

import argparse
import functools
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        if self.path != "/save":
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
        out = Path(self.directory) / "meld_speaker_qc.csv"
        out.write_text(body, encoding="utf-8")
        n = max(len(body.strip().splitlines()) - 1, 0)
        msg = f"saved {n} labelled clips to {out} at {datetime.now():%H:%M:%S}"
        print(msg, flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(msg.encode())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", required=True)
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    handler = functools.partial(Handler, directory=str(Path(a.folder).resolve()))
    print(f"open http://127.0.0.1:{a.port}/label_tool.html", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), handler).serve_forever()


if __name__ == "__main__":
    main()
