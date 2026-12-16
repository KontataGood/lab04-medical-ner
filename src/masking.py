
def mask_entities(text, entities):
    """
    Маскирует сущности справа налево.

    Пересекающиеся интервалы объединяются, чтобы не оставить
    часть потенциально чувствительных данных открытой.
    """
    spans = sorted(
        entities,
        key=lambda e: (e["start"], e["end"])
    )

    # Проверяем границы и типы
    for e in spans:
        if not (0 <= e["start"] < e["end"] <= len(text)):
            raise ValueError(f"Некорректный диапазон: {e}")

        if not e.get("type"):
            raise ValueError(f"Не указан тип сущности: {e}")

    # Объединяем пересекающиеся интервалы
    merged = []

    for e in spans:
        current = {
            "start": e["start"],
            "end": e["end"],
            "type": e["type"]
        }

        if merged and current["start"] < merged[-1]["end"]:
            merged[-1]["end"] = max(
                merged[-1]["end"],
                current["end"]
            )
            merged[-1]["type"] = "ПЕРСОНАЛЬНЫЕ_ДАННЫЕ"
        else:
            merged.append(current)

    # Маскируем справа налево
    for e in reversed(merged):
        text = (
            text[:e["start"]]
            + f"[{e['type']}]"
            + text[e["end"]:]
        )

    return text
