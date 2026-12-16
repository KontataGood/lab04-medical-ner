import json
import random
from pathlib import Path

SEED = 42
OUT = Path("data/synthetic.jsonl")
NAMES = ["Анна Смирнова", "Иван Петров", "Мария Соколова", "Павел Орлов",
         "Елена Волкова", "Дмитрий Морозов", "Ольга Кузнецова", "Сергей Новиков",
         "Ирина Павлова", "Алексей Фёдоров", "Наталья Белова", "Михаил Егоров"]
PLACES = ["Петрозаводск", "Кондопога", "Сортавала", "Медвежьегорск",
          "Олонец", "Костомукша", "Беломорск", "Сегежа"]
ORGS = ["Городская клиника № 2", "Медицинский центр «Север»",
        "Республиканская больница", "Клиника «Здоровье»"]
NEGATIVE_TEMPLATES = [
    "Жалобы на головную боль и слабость сохраняются три дня.",
    "Рекомендовано повторить общий анализ крови через неделю.",
    "Температура нормализовалась, состояние удовлетворительное.",
    "Назначено наблюдение в динамике без изменения терапии.",
    "УЗИ органов брюшной полости без значимых отклонений.",
    "Пациенту рекомендован щадящий режим и контроль симптомов."
]

# Every template family has a unique sentence structure and is assigned
# wholly to exactly one split. No template string is reused across splits.
SPLITS = {
    **{f"pos-{i:02d}": "train" for i in range(8)},
    "pos-08": "validation", "pos-09": "validation",
    "pos-10": "test", "pos-11": "test",
    "neg-00": "train", "neg-01": "train", "neg-02": "train",
    "neg-03": "validation", "neg-04": "test", "neg-05": "test",
}

def make_record(text, entity_pairs, idx, group_id):
    entities, cursor = [], 0
    for surface, typ in entity_pairs:
        start = text.find(surface, cursor)
        if start < 0:
            raise ValueError(f"Не найден фрагмент {surface!r} в {text!r}")
        end = start + len(surface)
        entities.append({"start": start, "end": end, "type": typ, "text": surface})
        cursor = end
    previous_end = 0
    for e in entities:
        assert 0 <= e["start"] < e["end"] <= len(text)
        assert e["start"] >= previous_end
        assert text[e["start"]:e["end"]] == e["text"]
        previous_end = e["end"]
    return {
        "id": f"syn-{idx:04d}", "group_id": group_id,
        "split": SPLITS[group_id], "text": text,
        "entities": entities, "seed": SEED
    }

def positive_record(tid, rep, idx, rng):
    name, place, org = rng.choice(NAMES), rng.choice(PLACES), rng.choice(ORGS)
    date = f"{rng.randint(1,28):02d}.{rng.randint(1,12):02d}.2025"
    phone = f"+7 9{rng.randint(10,99)} {rng.randint(100,999)}-{rng.randint(10,99)}-{rng.randint(10,99)}"
    email = f"synthetic{tid:02d}_{rep:02d}@example.test"
    pid = f"MED-{tid:02d}{rep:04d}"
    age = f"{rng.randint(18,89)} лет"

    # Twelve genuinely distinct phrasings; do not reduce this to tid % 4.
    templates = [
      (f"{name} ({age}) зарегистрирован(а) {date} в учреждении {org}, {place}. Связь: {phone}, {email}. Код карты {pid}.",
       [(name,"ИМЯ"),(age,"ВОЗРАСТ"),(date,"ДАТА"),(org,"ОРГАНИЗАЦИЯ"),(place,"МЕСТО"),(phone,"ТЕЛЕФОН"),(email,"ПОЧТА"),(pid,"ИДЕНТИФИКАТОР")]),
      (f"Карта {pid} оформлена для {name}; возраст — {age}. Приём состоялся {date}. Клиника {org} находится в {place}. Контакты пациента: {email}; {phone}.",
       [(pid,"ИДЕНТИФИКАТОР"),(name,"ИМЯ"),(age,"ВОЗРАСТ"),(date,"ДАТА"),(org,"ОРГАНИЗАЦИЯ"),(place,"МЕСТО"),(email,"ПОЧТА"),(phone,"ТЕЛЕФОН")]),
      (f"{date}, {place}: в {org} обратился(ась) {name}, {age}. Для обратной связи оставлены {phone} и {email}; номер записи {pid}.",
       [(date,"ДАТА"),(place,"МЕСТО"),(org,"ОРГАНИЗАЦИЯ"),(name,"ИМЯ"),(age,"ВОЗРАСТ"),(phone,"ТЕЛЕФОН"),(email,"ПОЧТА"),(pid,"ИДЕНТИФИКАТОР")]),
      (f"Пациент {name} из города {place} (возраст {age}) принят учреждением «{org}» {date}. Персональный код: {pid}. Телефон {phone}, электронная почта {email}.",
       [(name,"ИМЯ"),(place,"МЕСТО"),(age,"ВОЗРАСТ"),(org,"ОРГАНИЗАЦИЯ"),(date,"ДАТА"),(pid,"ИДЕНТИФИКАТОР"),(phone,"ТЕЛЕФОН"),(email,"ПОЧТА")]),
      (f"В журнал внесены сведения: {name}; {age}; дата визита {date}; место — {place}. Организация: {org}. Идентификатор {pid}; контакты {phone} / {email}.",
       [(name,"ИМЯ"),(age,"ВОЗРАСТ"),(date,"ДАТА"),(place,"МЕСТО"),(org,"ОРГАНИЗАЦИЯ"),(pid,"ИДЕНТИФИКАТОР"),(phone,"ТЕЛЕФОН"),(email,"ПОЧТА")]),
      (f"Обращение № {pid}: {org}, адрес обслуживания — {place}. Заявитель {name}, {age}; дата оформления {date}. Тел. {phone}; e-mail {email}.",
       [(pid,"ИДЕНТИФИКАТОР"),(org,"ОРГАНИЗАЦИЯ"),(place,"МЕСТО"),(name,"ИМЯ"),(age,"ВОЗРАСТ"),(date,"ДАТА"),(phone,"ТЕЛЕФОН"),(email,"ПОЧТА")]),
      (f"Контактные данные ({phone}, {email}) относятся к пациенту {name}, которому {age}. Он(а) посетил(а) {org} в {place} {date}; регистрационный код {pid}.",
       [(phone,"ТЕЛЕФОН"),(email,"ПОЧТА"),(name,"ИМЯ"),(age,"ВОЗРАСТ"),(org,"ОРГАНИЗАЦИЯ"),(place,"МЕСТО"),(date,"ДАТА"),(pid,"ИДЕНТИФИКАТОР")]),
      (f"Из {place} направлен(а) {name}, возраст {age}. Направление принято: {org}; дата {date}. В базе указан {pid}, для связи — {email} и {phone}.",
       [(place,"МЕСТО"),(name,"ИМЯ"),(age,"ВОЗРАСТ"),(org,"ОРГАНИЗАЦИЯ"),(date,"ДАТА"),(pid,"ИДЕНТИФИКАТОР"),(email,"ПОЧТА"),(phone,"ТЕЛЕФОН")]),
      (f"Получатель медицинской услуги — {name} ({age}); населённый пункт {place}. Организация {org} внесла запись от {date}. Идентификатор: {pid}. Телефон для связи {phone}; почта {email}.",
       [(name,"ИМЯ"),(age,"ВОЗРАСТ"),(place,"МЕСТО"),(org,"ОРГАНИЗАЦИЯ"),(date,"ДАТА"),(pid,"ИДЕНТИФИКАТОР"),(phone,"ТЕЛЕФОН"),(email,"ПОЧТА")]),
      (f"Сведения о визите {date} сохранены в {org} ({place}). Пациент: {name}, возрастная группа — {age}. Код {pid}. Адрес электронной почты {email}; номер {phone}.",
       [(date,"ДАТА"),(org,"ОРГАНИЗАЦИЯ"),(place,"МЕСТО"),(name,"ИМЯ"),(age,"ВОЗРАСТ"),(pid,"ИДЕНТИФИКАТОР"),(email,"ПОЧТА"),(phone,"ТЕЛЕФОН")]),
      (f"Для {name} создана карточка {pid}. Дата регистрации — {date}; возраст пациента {age}. Медицинская площадка: {org}, {place}. Средства связи: {phone} и {email}.",
       [(name,"ИМЯ"),(pid,"ИДЕНТИФИКАТОР"),(date,"ДАТА"),(age,"ВОЗРАСТ"),(org,"ОРГАНИЗАЦИЯ"),(place,"МЕСТО"),(phone,"ТЕЛЕФОН"),(email,"ПОЧТА")]),
      (f"Запись {pid} подтверждает обращение {name} ({age}) в {org}, расположенную в городе {place}. Дата посещения {date}. Контактный телефон {phone}, почтовый адрес {email}.",
       [(pid,"ИДЕНТИФИКАТОР"),(name,"ИМЯ"),(age,"ВОЗРАСТ"),(org,"ОРГАНИЗАЦИЯ"),(place,"МЕСТО"),(date,"ДАТА"),(phone,"ТЕЛЕФОН"),(email,"ПОЧТА")]),
    ]
    text, pairs = templates[tid]
    return make_record(text, pairs, idx, f"pos-{tid:02d}")

def main():
    rng = random.Random(SEED)
    rows, idx = [], 0
    for tid in range(12):
        for rep in range(15):
            rows.append(positive_record(tid, rep, idx, rng))
            idx += 1
    for neg_id, template in enumerate(NEGATIVE_TEMPLATES):
        group = f"neg-{neg_id:02d}"
        for _ in range(5):
            rows.append(make_record(template, [], idx, group))
            idx += 1
    rng.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Assert group and exact template text isolation between splits.
    group_split, text_split, class_counts = {}, {}, {}
    for row in rows:
        assert group_split.setdefault(row["group_id"], row["split"]) == row["split"]
        assert text_split.setdefault(row["text"], row["split"]) == row["split"], \
            "Одинаковый текст попал в разные split"
        for e in row["entities"]:
            class_counts[e["type"]] = class_counts.get(e["type"], 0) + 1
    assert len(rows) == 210
    assert all(class_counts.get(t, 0) >= 25 for t in
               ["ИМЯ","ДАТА","ТЕЛЕФОН","ПОЧТА","ИДЕНТИФИКАТОР","МЕСТО","ОРГАНИЗАЦИЯ","ВОЗРАСТ"])
    print(f"Создано записей: {len(rows)}")
    for split in ("train", "validation", "test"):
        part = [r for r in rows if r["split"] == split]
        print(f"{split}: {len(part)} записей, "
              f"{sum(bool(r['entities']) for r in part)} положительных, "
              f"{sum(not r['entities'] for r in part)} отрицательных")
    print("Сущностей по классам:", class_counts)
    print("Проверка: группы и точные тексты не пересекаются между split — OK")

if __name__ == "__main__":
    main()
