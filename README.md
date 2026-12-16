# Лабораторная работа №4 — NER для обезличивания медицинских текстов

Стартовый проект использует **только синтетические данные**. Не добавляйте реальные медицинские записи или идентификаторы.

## Быстрый запуск
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py
python src/rules_baseline.py
```

## Обучение RuBERT
После установки PyTorch под вашу CUDA/ОС:
```bash
pip install -r requirements-train.txt
python src/train_bert.py
```
По умолчанию используется `DeepPavlov/rubert-base-cased`. Перед запуском проверьте доступность модели и совместимость версий библиотек. Обучение требует интернета для первоначальной загрузки модели; сами тексты корпуса остаются локальными.

## Структура
- `data/synthetic.jsonl` — синтетический корпус.
- `src/generate_data.py` — генератор.
- `src/rules_baseline.py` — regex baseline для телефона, email и ID.
- `src/train_bert.py` — fine-tuning RuBERT для token classification.
- `src/evaluate.py` — строгая entity-level оценка по точным границам и типу.
- `src/masking.py` — маскирование справа налево.
- `reports/lab04-report.md` — шаблон отчёта.

Это каркас, а не готовый отчёт: метрики появятся только после фактического запуска. Зафиксируйте seed, параметры, версии библиотек и оборудование.
