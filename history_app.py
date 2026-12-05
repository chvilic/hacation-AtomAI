import json
from collections import Counter
from io import BytesIO

import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from nutrition import FOOD_NAMES
from show_lists import get_scene, list_scenes


def show_detection_result(image, detections, caption):
    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)
    counts = Counter()

    for detection in detections:
        fruit = detection["class_name"]
        confidence = detection["confidence"]
        x1, y1, x2, y2 = detection["bbox_xyxy"]

        draw.rectangle((x1, y1, x2, y2), outline="yellow", width=3)
        draw.text((x1 + 4, y1 + 4), f"{fruit} {confidence:.0%}", fill="yellow")
        counts[fruit] += 1

    st.image(annotated_image, caption=caption)
    st.write(
        f"Яблоки: {counts['apple']} · Бананы: {counts['banana']} · "
        f"Груши: {counts['pear']} · Апельсины: {counts['orange']}"
    )
    extra_counts = [
        f"{FOOD_NAMES.get(food, food)}: {count}"
        for food, count in counts.items()
        if food not in {"apple", "banana", "pear", "orange"}
    ]
    if extra_counts:
        st.write(" · ".join(extra_counts))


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
