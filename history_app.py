import json
from collections import Counter
from io import BytesIO

import streamlit as st
from PIL import Image, ImageOps

from annotations import render_detections
from detection_ui import show_class_counts
from show_lists import get_scene, list_scenes


def show_detection_result(image, detections, caption):
    st.image(render_detections(image, detections), caption=caption)
    show_class_counts(Counter(item["class_name"] for item in detections))


def show_history():
    st.title("История")

    scenes = list_scenes()
    if not scenes:
        st.info("Сохранённых сцен пока нет.")
        return

    labels = {}
    for scene in scenes:
        scene_id = scene["id"]
        labels[scene_id] = (
            f"№{scene_id} — {scene['source_name']} — {scene['created_at']}"
        )

    selected_id = st.selectbox(
        "Выбери запись",
        options=list(labels),
        format_func=labels.get,
    )

    scene = get_scene(selected_id)
    if scene is None:
        st.warning("Запись не найдена.")
        return

    if scene["video_time_ms"] is not None:
        seconds = scene["video_time_ms"] / 1000
        st.write(f"Время кадра в видео: {seconds:.2f} с")

    with Image.open(BytesIO(scene["image_bytes"])) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    show_detection_result(image, scene["detections"], scene["source_name"])

    export_record = {key: value for key, value in scene.items() if key != "image_bytes"}
    st.download_button(
        "Скачать запись JSON",
        data=json.dumps(export_record, ensure_ascii=False, indent=2),
        file_name=f"scene_{selected_id}.json",
        mime="application/json",
    )


if __name__ == "__main__":
    show_history()
