# Симулятор навигации по магнитному маяку

Основная визуализация:
```sh
# 1. Собрать все 16 JSON-файлов (и вывести в консоль сводку по №6/7, №13, №15)
uv run python scripts/collect_viz_sprint1.py

# 2. Отрендерить все 16 PNG строго из JSON
uv run python scripts/render_viz_sprint1.py

# 3. Проверить размеры сгенерированных файлов и прогнать весь pytest
ls -lh reports/viz/sprint1/data/ reports/viz/sprint1/plots/
uv run pytest -W error::RuntimeWarning
```

Визуализация ограничений модели:
```sh
# 1. Собрать все 5 JSON стресс-тестов и вывести таблицу порогов «поломки»
uv run python scripts/collect_viz_sprint2.py

# 2. Отрендерить все 5 PNG строго из JSON
uv run python scripts/render_viz_sprint2.py

# 3. Прогнать полный pytest с -W error::RuntimeWarning
uv run pytest -W error::RuntimeWarning
```
