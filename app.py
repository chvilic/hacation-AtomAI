import os
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from accounts import SESSION_COOKIE, session_user
from detection_ui import clear_nutrition, select_classes, show_nutrition
from detector import FruitDetector
from history_app import show_detection_result, show_history
from save_scene import save_scene
from video_app import show_video_upload


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "best.pt"


def clear_photo_result():
    st.session_state.pop("photo_result", None)
    clear_nutrition("photo")


def show_photo_upload(owner_id):
    source_choice = st.radio(
        "Источник фото", ["Загрузить файл", "Снять с камеры"], horizontal=True,
        key="photo_source", on_change=clear_photo_result,
    )
    if source_choice == "Снять с камеры":
        uploaded_file = st.camera_input("Сделать фото", on_change=clear_photo_result)
        source_name = "camera-photo.jpg"
    else:
        uploaded_file = st.file_uploader(
            "Загрузите фото", type=["jpg", "jpeg", "png"], on_change=clear_photo_result
        )
        source_name = uploaded_file.name if uploaded_file is not None else ""
    if uploaded_file is None:
        return

    image_bytes = uploaded_file.getvalue()
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except OSError:
        st.error("Не удалось открыть фото. Выберите файл JPEG или PNG.")
        return

    classes = select_classes("photo_classes", "Какие продукты искать на фото", clear_photo_result)
    if st.button("Распознать", type="primary", key="detect_photo", disabled=not classes):
        weights_path = Path(os.environ.get("ATOMAI_WEIGHTS") or DEFAULT_WEIGHTS)
        if not weights_path.is_file():
            st.error("Файл весов не найден. Положи best.pt в weights/ или укажи путь в ATOMAI_WEIGHTS.")
            return

        clear_nutrition("photo")
        with st.spinner("Распознаём фрукты…"):
            detections = FruitDetector(str(weights_path)).detect_photo(image, class_names=classes)
        st.session_state["photo_result"] = {"detections": detections}

    result = st.session_state.get("photo_result")
    if result is None:
        st.image(image, caption="Исходное фото")
        return

    show_detection_result(image, result["detections"], source_name)
    show_nutrition({item["class_name"] for item in result["detections"]}, "photo")
    if "scene_id" in result:
        st.success(f"Сцена сохранена. Запись №{result['scene_id']}.")
    elif st.button("Сохранить сцену", key="save_photo"):
        result["scene_id"] = save_scene(
            image_bytes=image_bytes,
            source_type="photo",
            source_name=source_name,
            detections=result["detections"],
            owner_id=owner_id,
        )
        st.rerun()


def main():
    st.title("Распознавание фруктов")
    user = session_user(st.context.cookies.get(SESSION_COOKIE))
    if user is None:
        st.info("Откройте приложение через serve_local.py и войдите в свой аккаунт.")
        st.markdown("[Войти в AtomAI](/account)")
        return
    if st.session_state.get("account_owner_id") != user.id:
        st.session_state.clear()
        st.session_state["account_owner_id"] = user.id

    st.sidebar.write(f"Аккаунт: {user.username}")
    st.sidebar.html(
        '<form action="/account/sign-out" method="post" target="_top">'
        '<button type="submit">Выйти</button></form>'
    )
    photo_tab, video_tab, history_tab = st.tabs(["Фото", "Видео", "История"])
    with photo_tab:
        show_photo_upload(user.id)
    with video_tab:
        show_video_upload(Path(os.environ.get("ATOMAI_WEIGHTS") or DEFAULT_WEIGHTS), user.id)
    with history_tab:
        show_history(user.id)


if __name__ == "__main__":
    main()
