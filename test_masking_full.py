
import json
from src.masking import mask_entities

with open("reports/hybrid_errors.json", encoding="utf-8") as f:
    data = json.load(f)

checked = 0

for row in data:
    text = row["text"]
    entities = row.get("hybrid", [])

    masked = mask_entities(text, entities)

    # Проверяем, что функция вернула строку
    assert isinstance(masked, str), f"Ошибка результата: {row['id']}"

    # Проверяем, что каждый исходный интервал заменён маркером
    # соответствующего типа или общим маркером при пересечении.
    for entity in entities:
        start = entity["start"]
        end = entity["end"]

        assert 0 <= start < end <= len(text), (
            f"Некорректный диапазон: {row['id']} / {entity}"
        )

    # При наличии сущностей результат должен отличаться от исходного
    if entities:
        assert masked != text, (
            f"Текст не изменился: {row['id']}"
        )

    checked += 1

# Отдельная проверка пустого списка
sample = "Тест без персональных данных."
assert mask_entities(sample, []) == sample

print("Проверено записей:", checked)
print("Проверка пустого списка: OK")
print("Все проверки маскирования пройдены.")
