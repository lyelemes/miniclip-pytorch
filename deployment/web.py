"""Adds a home page and image previews to the API.

Run:  uvicorn deployment.web:app --reload
"""

import os

from fastapi import HTTPException
from fastapi.responses import FileResponse

from deployment.app import app, state

HOME = os.path.join(os.path.dirname(__file__), "index.html")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(HOME)


@app.get("/images/{name}", include_in_schema=False)
def image(name: str):
    # Only files listed in the image cache can be served.
    for path in state.get("images", {}).get("items", []):
        if os.path.basename(path) == name and os.path.isfile(path):
            return FileResponse(path)
    raise HTTPException(404, "Image not found.")
