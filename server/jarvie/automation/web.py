"""Local automation dashboard."""

from datetime import datetime

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from .. import automation
from ..config import TZ
from ..dashboard import back, render
from . import schedules


def add_routes(app: FastAPI) -> None:
    @app.get("/automation")
    def page(request: Request) -> HTMLResponse:
        enabled = automation.enabled()
        feed = []
        if enabled:
            from . import notices

            feed = notices.recent()
        response = render(
            request,
            "automation.html",
            "/automation",
            enabled=enabled,
            schedules=schedules.schedules(datetime.now(TZ)) if enabled else [],
            timezone=TZ,
            feed=feed,
        )
        response.headers["Cache-Control"] = "private, no-store"
        return response

    @app.post("/automation/{name}/{action}")
    def change(name: str, action: str, slot: str = Form("")) -> RedirectResponse:
        if not automation.enabled():
            raise HTTPException(403, "Automation is disabled")
        if not schedules.change(name, action, slot):
            raise HTTPException(409, "Schedule or failed slot unavailable")
        return back("/automation")
