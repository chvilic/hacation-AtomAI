FROM python:3.15.2-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    YOLO_CONFIG_DIR=/opt/atomai/data/app/ultralytics

WORKDIR /opt/atomai

RUN apt-get -o APT::Update::Error-Mode=any -o Acquire::Retries=1 -o Acquire::http::Timeout=12 update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0+cpu torchvision==0.29.2+cpu \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY accounts.py account_web.py serve_local.py annotations.py detection_ui.py app.py detect_video.py detector.py history_app.py init_db.py nutrition.py save_scene.py show_lists.py video_app.py video_camera.js video_tracking.py ./
COPY weights/best.pt weights/best.pt
COPY pwa/www pwa/www

RUN useradd --create-home --uid 10001 atomai \
    && mkdir -p data/app \
    && chown atomai:atomai data/app
USER atomai

ENV ATOMAI_SERVER_HOST=0.0.0.0 \
    ATOMAI_SERVER_PORT=8501 \
    FORWARDED_ALLOW_IPS=*

EXPOSE 8501
CMD ["python", "serve_local.py"]
