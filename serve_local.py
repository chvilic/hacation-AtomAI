from pathlib import Path

import uvicorn
from streamlit import App, config
from starlette.responses import FileResponse
from starlette.routing import Route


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


def main():
    config.set_option("server.baseUrlPath", "app")
    config.set_option("browser.gatherUsageStats", False)

    routes = [
        asset("/", "index.html", "text/html"),
        asset("/manifest.webmanifest", "manifest.webmanifest", "application/manifest+json"),
        asset("/pwa.js", "pwa.js", "application/javascript"),
        asset("/sw.js", "sw.js", "application/javascript"),
        asset("/icon-192.png", "icon-192.png", "image/png"),
        asset("/icon-512.png", "icon-512.png", "image/png"),
    ]
    app = App(ROOT / "app.py", routes=routes)
    uvicorn.run(app, host="127.0.0.1", port=8080, ws_max_size=210 * 1024 * 1024)


if __name__ == "__main__":
    main()
