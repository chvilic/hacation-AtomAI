from html import escape
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

from accounts import (
    SESSION_COOKIE,
    SESSION_TTL_SECONDS,
    authenticate_user,
    end_session,
    register_user,
    session_user,
    start_session,
)
from save_scene import DATABASE_PATH
from show_lists import get_scene


PRIVATE_HEADERS = {"Cache-Control": "private, no-store"}


def allowed_form(request):
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    origin = origin or referer or ""
    expected = urlsplit(str(request.base_url))
    try:
        actual = urlsplit(origin)
    except ValueError:
        return False
    return (expected.scheme, expected.netloc) == (actual.scheme, actual.netloc)


def account_page(message=""):
    status = f'<p class="error" role="alert">{escape(message)}</p>' if message else ""
    return HTMLResponse(f'''<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Вход в AtomAI</title>
<link rel="icon" href="/icon-192.png">
<style>
  body {{ margin: 0; min-height: 100vh; display: grid; place-items: center; font: 16px system-ui, sans-serif; color: #182321; background: #f2f6f2; }}
  main {{ width: min(24rem, calc(100% - 3rem)); padding: 1.25rem; }}
  h1 {{ font-size: 2rem; margin: 0 0 1.25rem; }}
  label {{ display: block; margin: .8rem 0 .35rem; }}
  input {{ box-sizing: border-box; width: 100%; padding: .65rem; border: 1px solid #8b9a92; border-radius: .4rem; font: inherit; }}
  button {{ margin: 1rem .4rem 0 0; padding: .65rem .85rem; border: 1px solid #285941; border-radius: .4rem; font: inherit; cursor: pointer; }}
  button[value=login] {{ background: #285941; color: white; }}
  .error {{ color: #a12525; }}
</style>
<main>
  <h1>Вход в AtomAI</h1>
  {status}
  <form method="post" action="/account" target="_top">
    <label for="username">Логин</label>
    <input id="username" name="username" autocomplete="username" maxlength="32" required>
    <label for="password">Пароль</label>
    <input id="password" name="password" type="password" autocomplete="current-password" maxlength="128" required>
    <button name="action" value="login">Войти</button>
    <button name="action" value="register">Создать аккаунт</button>
  </form>
</main>
</html>''', status_code=400 if message else 200, headers=PRIVATE_HEADERS)


async def account(request):
    if request.method == "GET":
        if await run_in_threadpool(session_user, request.cookies.get(SESSION_COOKIE)):
            return RedirectResponse("/", status_code=303, headers=PRIVATE_HEADERS)
        return account_page()
    if not allowed_form(request):
        return Response(status_code=403, headers=PRIVATE_HEADERS)

    buffer = bytearray()
    async for chunk in request.stream():
        buffer.extend(chunk)
        if len(buffer) > 4096:
            return Response(status_code=413, headers=PRIVATE_HEADERS)
    try:
        fields = parse_qs(buffer.decode("utf-8"), keep_blank_values=True, max_num_fields=4)
        action = fields["action"][0]
        username = fields["username"][0]
        password = fields["password"][0]
    except (KeyError, ValueError):
        return account_page("Проверьте логин и пароль.")

    if action == "register":
        try:
            user = await run_in_threadpool(register_user, username, password)
        except ValueError as error:
            return account_page(str(error))
    elif action == "login":
        user = await run_in_threadpool(authenticate_user, username, password)
        if user is None:
            return account_page("Неверный логин или пароль.")
    else:
        return account_page("Выберите вход или создание аккаунта.")

    await run_in_threadpool(end_session, request.cookies.get(SESSION_COOKIE))
    token = await run_in_threadpool(start_session, user.id)
    response = RedirectResponse("/", status_code=303, headers=PRIVATE_HEADERS)
    response.set_cookie(
        SESSION_COOKIE, token, max_age=SESSION_TTL_SECONDS, httponly=True,
        secure=request.url.scheme == "https", samesite="lax",
    )
    return response


def sign_out(request):
    if not allowed_form(request):
        return Response(status_code=403, headers=PRIVATE_HEADERS)
    end_session(request.cookies.get(SESSION_COOKIE))
    response = RedirectResponse("/account", status_code=303, headers=PRIVATE_HEADERS)
    response.delete_cookie(SESSION_COOKIE, secure=request.url.scheme == "https", httponly=True, samesite="lax")
    return response


def serve_history(request):
    user = session_user(request.cookies.get(SESSION_COOKIE))
    if user is None:
        return Response(status_code=401, headers=PRIVATE_HEADERS)

    scene_id = request.path_params["scene_id"]
    asset = request.path_params["asset"]
    if asset not in {"record", "preview", "video", "download"}:
        return Response(status_code=404, headers=PRIVATE_HEADERS)
    scene = get_scene(scene_id, user.id, include_media=asset != "record")
    if scene is None:
        return Response(status_code=404, headers=PRIVATE_HEADERS)

    if asset == "record":
        headers = {**PRIVATE_HEADERS, "Content-Disposition": f'attachment; filename="scene_{scene_id}.json"'}
        return Response(json.dumps(scene, ensure_ascii=False, indent=2), media_type="application/json", headers=headers)
    if asset == "preview" and not scene["is_full_video"]:
        from annotations import render_detections

        with Image.open(BytesIO(scene["image_bytes"])) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        encoded = BytesIO()
        render_detections(image, scene["detections"]).save(encoded, format="PNG")
        return Response(encoded.getvalue(), media_type="image/png", headers=PRIVATE_HEADERS)
    if asset not in {"video", "download"} or not scene["is_full_video"]:
        return Response(status_code=404, headers=PRIVATE_HEADERS)

    file = NamedTemporaryFile(suffix=".mp4", prefix="history-", dir=DATABASE_PATH.parent, delete=False)
    path = Path(file.name)
    try:
        with file:
            file.write(scene["video_bytes"])
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    filename = f"{Path(scene['source_name']).stem}-annotated.mp4" if asset == "download" else None
    return FileResponse(
        path, media_type="video/mp4", filename=filename, headers=PRIVATE_HEADERS,
        background=BackgroundTask(path.unlink, missing_ok=True),
    )


ACCOUNT_ROUTES = [
    Route("/account", account, methods=["GET", "POST"]),
    Route("/account/sign-out", sign_out, methods=["POST"]),
    Route("/account/history/{scene_id:int}/{asset}", serve_history),
]
