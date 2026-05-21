#!/usr/bin/env python3
"""
Start Streamlit on Colab, then expose via ngrok (correct order).

Usage in Colab (from experiment-xgboost/):
    %pip install -q pyngrok
    !python scripts/run_streamlit_colab.py
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8501
HOST = "127.0.0.1"


def port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def wait_for_streamlit(timeout: int = 60) -> None:
    for i in range(timeout):
        if port_open(HOST, PORT):
            print(f"Streamlit ready on http://{HOST}:{PORT}")
            return
        time.sleep(1)
    raise RuntimeError(f"Streamlit did not start within {timeout}s on port {PORT}")


def main() -> None:
    try:
        from pyngrok import ngrok
    except ImportError:
        print("Install pyngrok: pip install pyngrok")
        sys.exit(1)

    ngrok.kill()

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app.py"),
        "--server.port",
        str(PORT),
        "--server.headless",
        "true",
        "--server.address",
        HOST,
        "--browser.gatherUsageStats",
        "false",
    ]
    print("Starting Streamlit:", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        wait_for_streamlit()
    except RuntimeError:
        out = proc.stdout.read() if proc.stdout else ""
        proc.kill()
        print(out)
        raise

    # Bind ngrok to IPv4 localhost (avoids [::1] connection refused on Colab)
    tunnel = ngrok.connect(f"{HOST}:{PORT}", bind_tls=True)
    print("\n" + "=" * 60)
    print("Open the Scanzer UI in your browser:")
    print(tunnel)
    print("=" * 60)
    print("Keep this cell running. Stop with Runtime → Interrupt execution.")

    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        ngrok.kill()


if __name__ == "__main__":
    main()
