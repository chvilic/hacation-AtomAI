from collections import Counter
from pathlib import Path

import streamlit as st

from nutrition import FOOD_NAMES, calculate_portion


def select_classes(key, label, on_change):
    classes = st.multiselect(
        label,
        options=list(FOOD_NAMES),
        default=list(FOOD_NAMES),
        format_func=FOOD_NAMES.__getitem__,
        key=key,
        on_change=on_change,
    )
    if not classes:
        st.info("Выберите хотя бы один продукт для распознавания.")
    return classes


def show_class_counts(counts):
    if not counts:
        st.info("Объекты выбранных классов не найдены.")
        return
    st.table([
        {"Продукт": FOOD_NAMES.get(name, name), "Количество": count}
        for name, count in counts.items()
    ])


def clear_nutrition(prefix):
    for food in st.session_state.pop(f"{prefix}_nutrition_foods", []):
        st.session_state.pop(f"{prefix}_nutrition_grams_{food}", None)


def show_nutrition(detected_foods, prefix):
    st.subheader("КБЖУ порции")
    foods = st.multiselect(
        "Продукты",
        options=list(FOOD_NAMES),
        default=[food for food in FOOD_NAMES if food in detected_foods],
        format_func=FOOD_NAMES.__getitem__,
        key=f"{prefix}_nutrition_foods",
    )
    st.caption("Укажи общий вес съедобной части каждого продукта в граммах. "
               "[Справочник USDA FoodData Central](https://fdc.nal.usda.gov/download-datasets/).")

    totals = Counter()
    for food in foods:
        grams = st.number_input(
            f"{FOOD_NAMES[food]} — масса, г", min_value=0, value=0, step=1,
            key=f"{prefix}_nutrition_grams_{food}",
        )
        if grams:
            totals.update(calculate_portion(food, grams))

    if totals:
        calories, proteins, fats, carbs = st.columns(4)
        calories.metric("Калории", f"{totals['kcal']:.1f} ккал")
        proteins.metric("Белки", f"{totals['protein_g']:.1f} г")
        fats.metric("Жиры", f"{totals['fat_g']:.1f} г")
        carbs.metric("Углеводы", f"{totals['carbs_g']:.1f} г")


def show_annotated_video(video_bytes, source_name, browser_playback, key):
    if browser_playback:
        st.video(video_bytes)
    else:
        st.info("Браузер может не воспроизвести этот MP4. Скачайте его для просмотра.")
    st.download_button(
        "Скачать видео с рамками",
        data=video_bytes,
        mime="video/mp4",
        file_name=f"{Path(source_name).stem}-annotated.mp4",
        key=key,
        on_click="ignore",
    )
