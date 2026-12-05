from base64 import b64decode
from binascii import Error as Base64Error
import logging
import os
import sqlite3
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import streamlit as st
from PIL import Image

from detect_video import annotate_video
from detection_ui import clear_nutrition, select_classes, show_annotated_video, show_class_counts, show_nutrition
from detector import FruitDetector
from history_app import show_detection_result
from nutrition import FOOD_NAMES
from save_scene import DATABASE_PATH, save_scene, save_video
from video_tracking import count_confirmed_tracks, summarize_tracks


LOGGER = logging.getLogger(__name__)
CAMERA_SECONDS = 30
CAMERA_BYTES = 12 * 1024 * 1024

video_camera = st.components.v2.component(
    name="video_camera",
    html="""
        <div class="camera-controls">
            <button type="button" data-start>Начать запись</button>
            <button type="button" data-stop disabled>Остановить запись</button>
        </div>
        <div role="status"></div>
        <video autoplay muted playsinline hidden aria-label="Предпросмотр камеры"></video>
    """,
    css="""
        .camera-controls { display: flex; flex-wrap: wrap; gap: .5rem; }
        button {
            font: inherit;
            color: var(--st-text-color);
            background: var(--st-background-color);
            border: 1px solid var(--st-border-color, #9da3ad);
            border-radius: .5rem;
            padding: .4rem .75rem;
            cursor: pointer;
        }
        button:disabled { opacity: .5; cursor: default; }
        [role=status]:not(:empty) { margin-top: .5rem; }
        video { width: 100%; max-height: 24rem; margin-top: .75rem; border-radius: .5rem; }
    """,
    js=Path(__file__).with_name("video_camera.js").read_text(encoding="utf-8"),
)


def encode_for_browser(source, output, *, camera=False):
    from imageio_ffmpeg import get_ffmpeg_exe

    camera_args = ["-t", str(CAMERA_SECONDS), "-vf", "fps=25"] if camera else []
    try:
        subprocess.run(
            [
                get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", str(source), "-an", *camera_args, "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        LOGGER.warning("MP4 conversion failed: %s", getattr(error, "stderr", None) or error)
        return False
    return True


def clear_video_result():
    for key in ("video_result", "video_frame", "video_choose_frame"):
        st.session_state.pop(key, None)
    clear_nutrition("video")


def capture_video():
    st.caption(f"Запись до {CAMERA_SECONDS} секунд.")
    camera = video_camera(
        key="record_video",
        data={"maxSeconds": CAMERA_SECONDS, "maxBytes": CAMERA_BYTES},
        on_recording_change=lambda: None,
    )
    if camera.recording:
        clear_video_result()
        st.session_state.pop("camera_video", None)
        try:
            if len(camera.recording) > 4 * ((CAMERA_BYTES + 2) // 3):
                raise ValueError("Запись слишком большая.")
            recording = b64decode(camera.recording, validate=True)
            with TemporaryDirectory(dir=DATABASE_PATH.parent) as temporary:
                source = Path(temporary) / "recording"
                output = Path(temporary) / "camera-video.mp4"
                source.write_bytes(recording)
                if not encode_for_browser(source, output, camera=True):
                    raise ValueError("Не удалось прочитать запись с камеры.")
                st.session_state["camera_video"] = output.read_bytes()
        except (Base64Error, OSError, ValueError) as error:
            st.error(f"{error} Попробуйте записать ролик ещё раз.")
    return st.session_state.get("camera_video")


def process_video(video_bytes, weights, class_names=FOOD_NAMES):
    detector = FruitDetector(str(weights))
    model = detector.model
    class_ids = [class_id for class_id, name in model.names.items() if name in class_names]
    if not class_ids:
        raise ValueError("В файле весов нет выбранных классов.")

    frame_detections = []

    with TemporaryDirectory(dir=DATABASE_PATH.parent) as temporary:
        source = Path(temporary) / "input.mp4"
        output = Path(temporary) / "result.mp4"
        source.write_bytes(video_bytes)
        frames, detected_frames, tracks, fps = annotate_video(
            model, source, output, 0.25, class_ids, on_detections=frame_detections.append,
        )
        browser_output = Path(temporary) / "browser.mp4"
        browser_playback = encode_for_browser(output, browser_output)
        return {
            "video": (browser_output if browser_playback else output).read_bytes(),
            "browser_playback": browser_playback,
            "frames": frames,
            "detected_frames": detected_frames,
            "tracks": tracks,
            "track_evidence": summarize_tracks(frame_detections, fps),
            "detections": frame_detections,
        }


def read_saved_frame(video_bytes, frame_index):
    with TemporaryDirectory(dir=DATABASE_PATH.parent) as temporary:
        source = Path(temporary) / "input.mp4"
        source.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(source))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or not fps > 0:
                raise ValueError("Не удалось открыть выбранный кадр.")
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("Не удалось подготовить изображение кадра.")
            return encoded.tobytes(), round(frame_index * 1000 / fps)
        finally:
            capture.release()


def show_video_upload(weights, owner_id):
    source_choice = st.radio(
        "Источник видео", ["Загрузить файл", "Снять с камеры"], horizontal=True,
        key="video_source", on_change=clear_video_result,
    )
    if source_choice == "Снять с камеры":
        video_bytes = capture_video()
        if video_bytes is None:
            return
        source_name = "camera-video.mp4"
        if "video_result" not in st.session_state:
            st.video(video_bytes)
    else:
        uploaded = st.file_uploader(
            "Загрузите видео MP4", type=["mp4"], key="video_upload", on_change=clear_video_result,
        )
        if uploaded is None:
            return
        video_bytes = uploaded.getbuffer()
        source_name = uploaded.name

    classes = select_classes("video_classes", "Какие продукты искать в видео", clear_video_result)
    if st.button("Распознать видео", type="primary", key="detect_video", disabled=not classes):
        if not weights.is_file():
            st.error("Файл весов не найден. Проверьте weights/best.pt или ATOMAI_WEIGHTS.")
            return
        clear_video_result()
        try:
            with st.spinner("Обрабатываем видео по кадрам…"):
                result = process_video(video_bytes, weights, classes)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            st.error(f"Не удалось обработать видео. {error}")
            return
        st.session_state["video_result"] = result

    result = st.session_state.get("video_result")
    if result is None:
        return

    show_annotated_video(result["video"], source_name, result["browser_playback"], key="download_video")
    st.write(
        f"Обработано кадров: {result['frames']} · "
        f"Кадров с детекциями: {result['detected_frames']}"
    )

    st.subheader("Найдено в видео")
    if "track_evidence" in result:
        with st.expander("Настроить подсчёт объектов"):
            duration_column, confidence_column = st.columns(2)
            min_seconds = duration_column.number_input(
                "Минимальное время подряд, с",
                min_value=0.0, value=1.0, step=0.25,
                key="video_min_seconds", on_change=clear_nutrition, args=("video",),
            )
            min_confidence = confidence_column.number_input(
                "Минимальная средняя уверенность, %",
                min_value=0, max_value=100, value=70, step=5,
                key="video_min_confidence", on_change=clear_nutrition, args=("video",),
            )
        class_counts = count_confirmed_tracks(result["track_evidence"], min_seconds, min_confidence / 100)
        st.caption(f"В подсчёте: {min_seconds:g} с подряд и средняя уверенность от {min_confidence}%.")
        show_class_counts(class_counts)
        show_nutrition(class_counts, "video")
        if "saved_video_id" in result:
            st.success(f"Видео сохранено в историю. Запись №{result['saved_video_id']}.")
        elif st.button("Сохранить видео в историю", key="save_full_video"):
            summary = {
                "browser_playback": result["browser_playback"],
                "frames": result["frames"],
                "detected_frames": result["detected_frames"],
                "class_counts": dict(class_counts),
                "min_seconds": min_seconds,
                "min_confidence_percent": min_confidence,
            }
            try:
                with st.spinner("Сохраняем видео в историю…"):
                    result["saved_video_id"] = save_video(source_name, result["video"], summary, owner_id=owner_id)
            except (OSError, ValueError, sqlite3.Error):
                LOGGER.exception("Failed to save video to history")
                st.error("Не удалось сохранить видео. Попробуйте ещё раз.")
            else:
                st.rerun()
    else:
        st.info("Нажмите «Распознать видео» ещё раз, чтобы применить пороги подсчёта.")

    if not st.checkbox("Выбрать кадр для истории", key="video_choose_frame"):
        return
    frame_number = st.number_input(
        "Номер кадра", min_value=1, max_value=result["frames"], value=1, step=1, key="video_frame",
    )
    try:
        image_bytes, time_ms = read_saved_frame(video_bytes, frame_number - 1)
    except (OSError, ValueError, cv2.error) as error:
        st.error(str(error))
        return
    detections = result["detections"][frame_number - 1]
    with Image.open(BytesIO(image_bytes)) as image:
        show_detection_result(image, detections, f"Кадр {frame_number} · {time_ms / 1000:.2f} с")

    if st.button("Сохранить кадр", key="save_video_frame"):
        scene_id = save_scene(
            image_bytes=image_bytes,
            source_type="video",
            source_name=source_name,
            detections=detections,
            video_time_ms=time_ms,
            owner_id=owner_id,
        )
        st.success(f"Кадр сохранён в историю. Запись №{scene_id}.")
