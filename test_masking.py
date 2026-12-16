
from src.masking import mask_entities

cases = [
    ("a.titova@demo.email", 159, 178, 159, 175),
    ("v.klimov@sample.net", 144, 163, 146, 163),
    ("e.samoylov@demo.info", 150, 170, 151, 170),
    ("p.anisimov@demo.ru", 129, 147, 131, 147),
]

for expected, rs, re, ms, me in cases:
    text = "Тестовый текст: " + expected
    offset = len("Тестовый текст: ")

    entities = [
        {
            "start": offset + rs - rs,
            "end": offset + len(expected),
            "type": "ПОЧТА"
        },
        {
            "start": offset + ms - rs,
            "end": offset + me - rs,
            "type": "ПОЧТА"
        }
    ]

    masked = mask_entities(text, entities)

    assert expected not in masked, (
        f"Email остался в тексте: {expected}"
    )

    print("OK:", expected, "->", masked)

print("\nВсе четыре проверки пройдены.")
