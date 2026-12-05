FOOD_NAMES = {
    "apple": "Яблоко",
    "banana": "Банан",
    "pear": "Груша",
    "orange": "Апельсин",
    "avocado": "Авокадо",
    "corn": "Кукуруза",
    "cucumber": "Огурец",
    "eggplant": "Баклажан",
    "kiwi": "Киви",
    "lemon": "Лимон",
    "mango": "Манго",
    "green_pepper": "Зелёный сладкий перец",
    "pomegranate": "Гранат",
    "potato": "Картофель",
    "tomato": "Помидор",
}


NUTRITION_PER_100_G = {
    "apple":       {"kcal": 52,  "protein_g": 0.26, "fat_g": 0.17,  "carbs_g": 13.81},
    "banana":      {"kcal": 89,  "protein_g": 1.09, "fat_g": 0.33,  "carbs_g": 22.84},
    "pear":        {"kcal": 57,  "protein_g": 0.36, "fat_g": 0.14,  "carbs_g": 15.23},
    "orange":      {"kcal": 47,  "protein_g": 0.94, "fat_g": 0.12,  "carbs_g": 11.75},
    "avocado":     {"kcal": 160, "protein_g": 2.00, "fat_g": 14.66, "carbs_g": 8.53},
    "corn":        {"kcal": 86,  "protein_g": 3.27, "fat_g": 1.35,  "carbs_g": 18.70},
    "cucumber":    {"kcal": 15,  "protein_g": 0.65, "fat_g": 0.11,  "carbs_g": 3.63},
    "eggplant":    {"kcal": 25,  "protein_g": 0.98, "fat_g": 0.18,  "carbs_g": 5.88},
    "kiwi":        {"kcal": 61,  "protein_g": 1.14, "fat_g": 0.52,  "carbs_g": 14.66},
    "lemon":       {"kcal": 29,  "protein_g": 1.10, "fat_g": 0.30,  "carbs_g": 9.32},
    "mango":       {"kcal": 60,  "protein_g": 0.82, "fat_g": 0.38,  "carbs_g": 14.98},
    "green_pepper":{"kcal": 20,  "protein_g": 0.86, "fat_g": 0.17,  "carbs_g": 4.64},
    "pomegranate": {"kcal": 83,  "protein_g": 1.67, "fat_g": 1.17,  "carbs_g": 18.70},
    "potato":      {"kcal": 77,  "protein_g": 2.05, "fat_g": 0.09,  "carbs_g": 17.49},
    "tomato":      {"kcal": 18,  "protein_g": 0.88, "fat_g": 0.20,  "carbs_g": 3.89},
}


def calculate_portion(food, grams):
    if grams < 0:
        raise ValueError("Масса не должна быть отрицательной")
    multiplier = grams / 100
    return {
        nutrient: amount * multiplier
        for nutrient, amount in NUTRITION_PER_100_G[food].items()
    }
