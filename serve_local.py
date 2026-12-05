import os
from pathlib import Path

import uvicorn
from streamlit import App, config
from starlette.responses import FileResponse, RedirectResponse
from starlette.routing import Route

from account_web import ACCOUNT_ROUTES, PRIVATE_HEADERS
from accounts import SESSION_COOKIE, session_user
from init_db import init_database


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "pwa" / "www"


def asset(url, filename, media_type):
    async def respond(request):
        return FileResponse(
            WEB_ROOT / filename,
            media_type=media_type,
            headers={"Cache-Control": "no-cache"},
        )

    return Route(url, respond)


def home(request):
    if session_user(request.cookies.get(SESSION_COOKIE)) is None:
        return RedirectResponse("/account", status_code=303, headers=PRIVATE_HEADERS)
    return FileResponse(WEB_ROOT / "index.html", media_type="text/html", headers=PRIVATE_HEADERS)


def create_app():
    init_database()
    config.set_option("server.baseUrlPath", "app")
    config.set_option("browser.gatherUsageStats", False)

    routes = [
        Route("/", home),
        *ACCOUNT_ROUTES,
        asset("/manifest.webmanifest", "manifest.webmanifest", "application/manifest+json"),
        asset("/pwa.js", "pwa.js", "application/javascript"),
        asset("/sw.js", "sw.js", "application/javascript"),
        asset("/icon-192.png", "icon-192.png", "image/png"),
        asset("/icon-512.png", "icon-512.png", "image/png"),
    ]
    return App(ROOT / "app.py", routes=routes)


def main():
    uvicorn.run(
        create_app(),
        host=os.environ.get("ATOMAI_SERVER_HOST", "127.0.0.1"),
        port=int(os.environ.get("ATOMAI_SERVER_PORT", "8080")),
        ws_max_size=210 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
