"""BurnVision application entry point.

Run locally with:
    python main.py
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

from nicegui import app, ui

from config import APP_HOST, APP_NAME, APP_PORT, ASSETS_DIR
from pages import (
    about,
    classification,
    dashboard,
    features,
    model_comparison,
    processing,
)


def _find_available_port(host: str, preferred_port: int, max_attempts: int = 20) -> int:
    """Return `preferred_port` if bindable, otherwise scan upward for a free port."""
    for candidate in range(preferred_port, preferred_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_port


# Serve static assets (logo, custom CSS)
app.add_static_files("/assets", str(Path(ASSETS_DIR)))

# Register all application routes
dashboard.register()
classification.register()
processing.register()
features.register()
model_comparison.register()
about.register()


if __name__ in {"__main__", "__mp_main__"}:
    requested_port = int(os.getenv("BURNVISION_PORT", str(APP_PORT)))
    active_port = _find_available_port(APP_HOST, requested_port)
    if active_port != requested_port:
        print(
            f"[BurnVision] Port {requested_port} is unavailable; "
            f"starting on http://{APP_HOST}:{active_port}"
        )

    ui.run(
        title=f"{APP_NAME} — Clinical Burn Severity Assessment",
        host=APP_HOST,
        port=active_port,
        dark=True,
        reload=False,
        show=os.getenv("BURNVISION_NO_BROWSER") != "1",
        favicon="🔥",
    )
