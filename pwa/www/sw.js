self.addEventListener("install", (event) => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
    const {request} = event;
    const url = new URL(request.url);
    if (request.mode !== "navigate" || url.origin !== self.location.origin || url.pathname !== "/") return;

    event.respondWith(fetch(request).catch(() => new Response(
        "<!doctype html><html lang=ru><meta charset=utf-8>" +
        "<meta name=viewport content='width=device-width, initial-scale=1'><title>AtomAI</title>" +
        "<h1>Нет связи с сервером AtomAI</h1><p>Проверьте подключение и обновите страницу.</p></html>",
        {headers: {"Content-Type": "text/html; charset=utf-8"}},
    )));
});
