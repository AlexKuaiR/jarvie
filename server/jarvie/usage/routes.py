"""The widget's routes, and the client page with the widget added to it."""

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from .service import UsageService, default_service
from .session import SESSION, SessionTotals

STATIC = Path(__file__).parent / "static"
WIDGET_TAG = '<script src="/usage/static/widget.js" defer></script>'
LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost"}


def _prebuilt_index() -> Path | None:
    try:
        from pipecat_ai_prebuilt.frontend import PipecatPrebuiltUI
    except ImportError as e:
        logger.warning("usage: prebuilt client not found, no bars: {}", e)
        return None
    return Path(PipecatPrebuiltUI.directory) / "index.html"


def page_with_widget(html: str) -> str:
    """Add the widget to the page. If the page's shape changes, it's returned as it was."""
    return html.replace("</head>", f"{WIDGET_TAG}\n</head>", 1)


def register_usage_routes(
    app: FastAPI, service: UsageService | None = None, session: SessionTotals = SESSION
) -> None:
    """Call before Pipecat's main(), so /client/ here wins over the runner's static mount."""
    usage = service or default_service()

    @app.get("/usage/data", include_in_schema=False)
    def usage_data(request: Request, refresh: bool = False) -> JSONResponse:
        # There's no login, so account figures are only for this machine, even if the runner is
        # started with --host on another address.
        if request.client is None or request.client.host not in LOCAL_CLIENTS:
            raise HTTPException(status_code=403)
        return JSONResponse(
            {
                "readings": [r.to_dict() for r in usage.read(force=refresh)],
                "session": session.to_dict(),
            },
            headers={"Cache-Control": "no-store"},
        )

    app.mount("/usage/static", StaticFiles(directory=STATIC), name="usage-static")

    index = _prebuilt_index()
    if index is None or not index.is_file():
        return

    @app.get("/client/", include_in_schema=False)
    def client_page() -> HTMLResponse:
        return HTMLResponse(page_with_widget(index.read_text()))
