"""Convenience launcher to run the Website and Backend REST API server."""

import os
import sys
import webbrowser
import threading
import time
import uvicorn


def main():
    port = int(os.environ.get("PORT", 8000))
    host = "127.0.0.1"
    url = f"http://{host}:{port}"

    print("=" * 70)
    print("ROAD DAMAGE DETECTION & RELATIVE SEVERITY ANALYSIS")
    print("CLASSICAL DIGITAL IMAGE PROCESSING (NO DEEP LEARNING)")
    print("=" * 70)
    print(f"Starting Backend API & Frontend Website server at: {url}")
    print(f"Interactive OpenAPI / Swagger Documentation:     {url}/docs")
    print("Press Ctrl+C to stop the server.")
    print("=" * 70)

    if "--no-browser" not in sys.argv:
        def open_browser():
            time.sleep(1.2)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=open_browser, daemon=True).start()

    uvicorn.run("backend.main:app", host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
