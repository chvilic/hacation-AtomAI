export default function ({parentElement, data, setTriggerValue}) {
    const preview = parentElement.querySelector("video");
    const start = parentElement.querySelector("[data-start]");
    const stop = parentElement.querySelector("[data-stop]");
    const status = parentElement.querySelector("[role=status]");
    let stream;
    let recorder;
    let timer;
    let disposed = false;

    function releaseCamera() {
        window.clearTimeout(timer);
        stream?.getTracks().forEach((track) => track.stop());
        preview.srcObject = null;
        preview.hidden = true;
        stop.disabled = true;
    }

    stop.onclick = () => {
        if (recorder?.state === "recording") {
            stop.disabled = true;
            recorder.stop();
        }
    };

    start.onclick = async () => {
        if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
            status.textContent = "Камера доступна на localhost или по HTTPS в браузере с поддержкой видеозаписи.";
            return;
        }

        start.disabled = true;
        status.textContent = "Разрешите браузеру использовать камеру…";
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {width: {ideal: 960}, height: {ideal: 540}, facingMode: {ideal: "environment"}},
            });
            if (disposed) {
                releaseCamera();
                return;
            }

            const mimeType = ["video/webm;codecs=vp8", "video/mp4", "video/webm"].find(
                (type) => MediaRecorder.isTypeSupported(type),
            );
            recorder = new MediaRecorder(stream, {mimeType, videoBitsPerSecond: 2_000_000});
            const chunks = [];
            let failed = false;

            recorder.ondataavailable = (event) => {
                if (event.data.size) chunks.push(event.data);
            };
            recorder.onerror = () => {
                failed = true;
                releaseCamera();
                start.disabled = false;
                status.textContent = "Не удалось записать видео. Попробуйте ещё раз.";
            };
            recorder.onstop = () => {
                releaseCamera();
                if (disposed || failed) return;

                const blob = new Blob(chunks);
                if (!blob.size || blob.size > data.maxBytes) {
                    start.disabled = false;
                    status.textContent = "Видео пустое или слишком большое. Запишите более короткий ролик.";
                    return;
                }

                status.textContent = "Подготавливаем запись…";
                const reader = new FileReader();
                reader.onload = () => {
                    if (disposed) return;
                    setTriggerValue("recording", reader.result.split(",", 2)[1]);
                    status.textContent = "";
                    start.disabled = false;
                };
                reader.onerror = () => {
                    if (disposed) return;
                    status.textContent = "Не удалось передать запись. Попробуйте ещё раз.";
                    start.disabled = false;
                };
                reader.readAsDataURL(blob);
            };

            preview.srcObject = stream;
            preview.hidden = false;
            recorder.start();
            stop.disabled = false;
            status.textContent = "Идёт запись…";
            timer = window.setTimeout(() => stop.click(), data.maxSeconds * 1000);
        } catch (error) {
            releaseCamera();
            if (disposed) return;
            start.disabled = false;
            status.textContent = error.name === "NotAllowedError"
                ? "Доступ к камере запрещён. Разрешите его в настройках браузера."
                : "Не удалось открыть камеру или начать запись.";
        }
    };

    return () => {
        disposed = true;
        if (recorder?.state === "recording") recorder.stop();
        releaseCamera();
        start.onclick = null;
        stop.onclick = null;
    };
}
