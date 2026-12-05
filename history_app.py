from collections import Counter

import streamlit as st

from annotations import render_detections
from detection_ui import show_class_counts
from show_lists import get_scene, list_scenes


def show_detection_result(image, detections, caption):
    st.image(render_detections(image, detections), caption=caption)
    show_class_counts(Counter(item["class_name"] for item in detections))


def show_history(owner_id):
    st.title("История")

    scenes = list_scenes(owner_id)
    if not scenes:
        st.info("Сохранённых сцен пока нет.")
        return

    labels = {}
    for scene in scenes:
        scene_id = scene["id"]
        if scene["is_full_video"]:
            kind = "Видео целиком"
        else:
            kind = "Кадр из видео" if scene["source_type"] == "video" else "Фото"
        labels[scene_id] = f"№{scene_id} — {kind} — {scene['source_name']} — {scene['created_at']}"

    selected_id = st.selectbox(
        "Выбери запись",
        options=list(labels),
        format_func=labels.get,
    )

    scene = get_scene(selected_id, owner_id, include_media=False)
    if scene is None:
        st.warning("Запись не найдена.")
        return

    base = f"/account/history/{selected_id}"
    if scene["is_full_video"]:
        summary = scene["video_summary"]
        if summary["browser_playback"]:
            st.html(f'<video controls playsinline preload="metadata" style="width:100%" src="{base}/video"></video>')
        st.markdown(f"[Скачать видео с рамками]({base}/download)")
        st.write(
            f"Обработано кадров: {summary['frames']} · "
            f"Кадров с детекциями: {summary['detected_frames']}"
        )
        st.caption(
            f"Пороги при сохранении: {summary['min_seconds']:g} с подряд "
            f"и средняя уверенность от {summary['min_confidence_percent']}%."
        )
        show_class_counts(summary["class_counts"])
    else:
        if scene["video_time_ms"] is not None:
            seconds = scene["video_time_ms"] / 1000
            st.write(f"Время кадра в видео: {seconds:.2f} с")
        st.html(f'<img src="{base}/preview" alt="Кадр с рамками" style="width:100%;object-fit:contain">')
        show_class_counts(Counter(item["class_name"] for item in scene["detections"]))

    st.markdown(f"[Скачать запись JSON]({base}/record)")
