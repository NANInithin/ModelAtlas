"""Serve the Vite build alongside the API in the production container."""

from pathlib import Path

from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from backend.main import app


class FrontendFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        resource = Path(path).parts[:1]
        if resource == ("api",):
            raise HTTPException(404)
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404 or resource == ("assets",):
                raise
            return await super().get_response("index.html", scope)


dist = Path(__file__).resolve().parent / "frontend" / "dist"
app.mount("/", FrontendFiles(directory=dist, html=True), name="frontend")
