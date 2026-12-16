def mask_entities(text, entities):
    """entities: list of dicts with start/end/type; masks from right to left."""
    spans = sorted(entities, key=lambda e: e["start"])
    prev = 0
    for e in spans:
        if not (0 <= e["start"] < e["end"] <= len(text)):
            raise ValueError(f"Некорректный диапазон: {e}")
        if e["start"] < prev:
            raise ValueError("Перекрывающиеся сущности")
        prev = e["end"]
    for e in reversed(spans):
        text = text[:e["start"]] + f"[{e['type']}]" + text[e["end"]:]
    return text
