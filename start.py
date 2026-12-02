"""Starts the API (internal only) and the Streamlit dashboard (public) in one container."""
import os
import subprocess
import sys
import time

import httpx

API_PORT = "8000"
PUBLIC_PORT = os.getenv("PORT", "7860")


def wait_for_api(timeout: int = 120) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{API_PORT}/health", timeout=2).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1)
    return False


def main() -> int:
    api = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "backend.main:app",
            "--host", "127.0.0.1", "--port", API_PORT,
        ]
    )
    dashboard = None
    try:
        if not wait_for_api():
            print("The API did not become healthy in time. Check the logs above.", flush=True)
            return 1

        os.environ["LLMWATCH_API_URL"] = f"http://127.0.0.1:{API_PORT}"
        dashboard = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                "--server.port", PUBLIC_PORT,
                "--server.address", "0.0.0.0",
                "--server.headless", "true",
            ]
        )

        # Stop everything if either program exits
        while api.poll() is None and dashboard.poll() is None:
            time.sleep(2)
        print("A process exited. Shutting down.", flush=True)
        return 1
    finally:
        for process in (dashboard, api):
            if process is not None and process.poll() is None:
                process.terminate()


if __name__ == "__main__":
    sys.exit(main())