"""
GramArogya AI - entrypoint for hosting platforms.

Starts the FastAPI server on the PORT from the environment (default 8000),
bound to 0.0.0.0 so the host can route traffic to it.
"""

import os

import uvicorn

from app.main import app  # noqa: F401  (re-exported for `uvicorn main:app`)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        reload=False,
    )