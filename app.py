import os
from collections import Counter
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from detector import FruitDetector
from history_app import show_detection_result, show_history
from init_db import init_database
from nutrition import FOOD_NAMES, calculate_portion
from save_scene import save_scene


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "best.pt"


def clear_photo_result():
    st.session_state.pop("photo_result", None)
    for food in st.session_state.pop("nutrition_foods", []):
        st.session_state.pop(f"nutrition_grams_{food}", None)


def show_nutrition(detections):
    st.subheader("КБЖУ порции")
    detected_foods = {item["class_name"] for item in detections}
    foods = st.multiselect(
        "Продукты",
        options=list(FOOD_NAMES),
        default=[food for food in FOOD_NAMES if food in detected_foods],
        format_func=FOOD_NAMES.__getitem__,
        key="nutrition_foods",
    )
    st.caption("Укажи массу съедобной части. Справочник на 100 г сырого продукта — "
               "[USDA FoodData Central](https://fdc.nal.usda.gov/download-datasets/).")

    totals = Counter()
    for food in foods:
        grams = st.number_input(
            f"{FOOD_NAMES[food]} — масса, г", min_value=0, value=0, step=1, key=f"nutrition_grams_{food}"
        )
        if grams > 0:
            totals.update(calculate_portion(food, grams))

    if totals:
        calories, proteins, fats, carbs = st.columns(4)
        calories.metric("Калории", f"{totals['kcal']:.1f} ккал")
        proteins.metric("Белки", f"{totals['protein_g']:.1f} г")
        fats.metric("Жиры", f"{totals['fat_g']:.1f} г")
        carbs.metric("Углеводы", f"{totals['carbs_g']:.1f} г")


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
        weights_path = Path(os.environ.get("ATOMAI_WEIGHTS") or DEFAULT_WEIGHTS)
        if not weights_path.is_file():
            st.error("Файл весов не найден. Положи best.pt в weights/ или укажи путь в ATOMAI_WEIGHTS.")
            return

        with st.spinner("Распознаём фрукты…"):
            detections = FruitDetector(str(weights_path)).detect_photo(image, class_names=FOOD_NAMES)
        st.session_state["photo_result"] = {"detections": detections}

    result = st.session_state.get("photo_result")
    if result is None:
        st.image(image, caption="Исходное фото")
        return

    show_detection_result(image, result["detections"], uploaded_file.name)
    show_nutrition(result["detections"])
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
