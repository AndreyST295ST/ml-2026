# Презентация «Магнитная навигация + ML-калибратор геометрии маяка»

## Структура
- `src/main.typ` — точка входа, подключение темы, 7 основных слайдов (`s01`–`s07`) и 12 слайдов приложения (`a01`–`a12`)
- `src/theme.typ` — палитра, `touying 0.6.1` (`university-theme`), компоненты `kpi-box`, `tbd`, `diagram-dot`
- `src/plots/` — графики на `@preview/lilaq:0.2.0`
- `diagrams/` — исходники Graphviz `.dot` (рендерятся через `@preview/diagraph` в Typst и опционально `dot -Tsvg`)
- `data/` — подготовленные JSON-данные (≤ 2000 точек) + `manifest.json`
- `images/` — 3D-рендеры траекторий из Python (`.svg`)
- `speech.md` — полный текст выступления и ответы на вопросы
- `MANIFEST.md` — провенанс всех чисел и список заглушек `⟨TBD⟩`

## Сборка PDF
Из корня проекта выполните:
```zsh
./presentation/compile.zsh
```
Скрипт последовательно запустит `scripts/prepare_presentation_data.py`, `scripts/render_presentation_3d.py`, при наличии `dot` отрендерит `.dot → .svg` и соберёт `presentation/out/out.pdf` через `typst compile`.

## Подключение реальных данных вместо заглушек
Если в `reports/viz/sprint1/data/` и `reports/viz/sprint2/data/` ещё нет JSON-файлов, сначала сгенерируйте их в окружении с PyTorch:
```bash
python3 scripts/collect_viz_sprint1.py
python3 scripts/collect_viz_sprint2.py
./presentation/compile.zsh
```
