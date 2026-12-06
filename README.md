# Баскетбол: броски и игроки

Ruslan Papina, группа М25-555

Мяч веду Калманом, ищу броски и учу три маленькие модели (last, mean, GRU) угадывать, попал мяч или нет. Игроков веду своим IoU-трекером и DeepSORT, плюс Re-ID и статистика движения.

Отчёт: [REPORT.md](REPORT.md)

## Что где

- `video_student.py` - чтение видео, маска движения, оптический поток
- `shots/outcome_student.py` - мяч, броски, модели и обучение
- `players/people_student.py` - трекеры, Re-ID, статистика
- `analysis/` - скрипты для отчёта
- `artifacts.zip` - обученные веса
- `project/`, `scripts/`, `tests/` - из заготовки, не трогал

Данных курса и `outputs/` в репе нет.

## Коротко о результатах

- броски на validation: GRU не ошибся ни разу (Brier 0.009), last угадывает 73%
- игроки: DeepSORT IDF1 0.444, recall 0.829, Re-ID 0.919
- все пороги из `scripts/check.py metrics` проходят

## Запуск

Python 3.12, данные курса положить в корень.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps deep-sort-realtime==1.3.2
python -m project run --models artifacts --output outputs
```

Можно не учить заново: распаковать `artifacts.zip` и запустить `python -m project evaluate --models artifacts --output outputs`.
