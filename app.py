import os
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from detector import FruitDetector
from history_app import show_detection_result, show_history
from init_db import init_database
from save_scene import save_scene


def clear_photo_result():
    st.session_state.pop("photo_result", None)


def show_photo_upload():
    uploaded_file = st.file_uploader(
        "Загрузите фото", type=["jpg", "jpeg", "png"], on_change=clear_photo_result
    )
    if uploaded_file is None:
        return

    image_bytes = uploaded_file.getvalue()
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except OSError:
        st.error("Не удалось открыть фото. Выберите файл JPEG или PNG.")
        return

    if st.button("Распознать", type="primary", key="detect_photo"):
        weights_path = os.environ.get("ATOMAI_WEIGHTS")
        if not weights_path or not Path(weights_path).is_file():
            st.error("Файл весов не найден. Укажи путь к best.pt в ATOMAI_WEIGHTS.")
            return

        with st.spinner("Распознаём фрукты…"):
            detections = FruitDetector(weights_path).detect(image)
        st.session_state["photo_result"] = {"detections": detections}

    result = st.session_state.get("photo_result")
    if result is None:
        st.image(image, caption="Исходное фото")
        return

    show_detection_result(image, result["detections"], uploaded_file.name)
    if "scene_id" in result:
        st.success(f"Сцена сохранена. Запись №{result['scene_id']}.")
    elif st.button("Сохранить сцену", key="save_photo"):
        result["scene_id"] = save_scene(
            image_bytes=image_bytes,
            source_type="photo",
            source_name=uploaded_file.name,
            detections=result["detections"],
        )
        st.rerun()


def main():
    st.title("Распознавание фруктов")
    init_database()
    photo_tab, history_tab = st.tabs(["Фото", "История"])
    with photo_tab:
        show_photo_upload()
    with history_tab:
        show_history()


if __name__ == "__main__":
    main()
