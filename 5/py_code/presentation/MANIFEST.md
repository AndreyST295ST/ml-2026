# MANIFEST презентации

## 1. Стек и зафиксированные версии пакетов
- **Typst каркас**: `@preview/touying:0.6.1`, тема `university-theme` (без логотипа, по указанию пользователя)
- **Графики**: `@preview/lilaq:0.2.0` (подключено централизованно в `src/plots/_common.typ`)
- **Диаграммы**: Graphviz `.dot` в `diagrams/*.dot` + `@preview/diagraph:0.3.3` (и опциональный экспорт `dot -Tsvg` в `compile.zsh`)
- **Векторная графика Typst**: `@preview/cetz:0.4.2`, `@preview/fletcher:0.5.8`
- **3D-траектории**: Python + `matplotlib` → `.svg` (`scripts/render_presentation_3d.py`)
- **Формат данных**: `.json` в `presentation/data/` (плоская схема для `lilaq`, ограничение `≤ 2000` точек на фигуру, детерминированное прореживание `seed=20260401`). Причина выбора JSON: совместимость со всеми версиями Typst 0.11+, при этом в основном проекте `mag_nav` также сохраняются CBOR-данные графиков.

## 2. Таблица провенанса (слайд → элемент → цифра → источник)

| Слайд | Элемент | Значение | Источник |
|---|---|---|---|
| S1 | KPI: 95-й перцентиль диполя `[1.05, 1.5)` | `526 мм` (`526.46 мм`) | `reports/gate05/gate05_report.md` |
| S1 | KPI: валидные решения диполя `[1.05, 1.5)` | `35.2%` (расходится `64.8%`) | `reports/gate05/gate05_report.md` |
| S1 | Нижняя полоса: RMS диполя без шума | `283.9 мм` (`283.85 мм`) | `reports/gate05/gate05_report.md` |
| S1 | 3D-траектория `s01_traj_3d.svg` | `⟨TBD⟩` (заглушка SVG) | `reports/viz/sprint1/data/01_traj_3d.json` (отсутствует в архиве) |
| S2 | График `s02_dipole_near_zone` | `⟨TBD⟩` (заглушка JSON) | `reports/viz/sprint1/data/05_beacon_err_vs_rho.json` (отсутствует) |
| S3 | KPI: ухудшение CatBoost без шума | `⟨TBD: прогон CatBoost⟩` | `ml_proto/` (нет CSV/JSON с итоговыми метриками) |
| S3 | Графики `s03_legacy_*` | `⟨TBD⟩` (заглушки JSON) | `distance_bins.csv`, `test_predictions.csv` (отсутствуют) |
| S4 | График `s04_canonical_uv` | Аналитика: A(0.25, 2.25), B(1.0, 4.5), $p_1=1.50$ | Математическая спецификация Варианта B (`s04_canonical_uv.json`) |
| S5 | KPI: полный шаг онлайн-кадра | `2.68 мс` (`2.675 мс`, `373.8 Гц`) | `reports/phase1/phase1_report.md` |
| S5 | KPI: время нейросети (`update`) | `0.65 мс` (`0.648 мс`) | `reports/phase1/phase1_report.md` |
| S5 | KPI: валидные решения решателя | `100%` (`100.00%`) | `reports/phase1/phase1_report.md` |
| S6 | Отношение ошибки в дальней зоне `[5, 15]` | `0.038` (без шума), `0.053` (1 нТл) | `reports/phase1/phase1_report.md` |
| S6 | Отношение ошибки в околоосевом режиме | `0.076` (`0.0758`) | `reports/phase1/phase1_report.md` |
| S6 | График `s06_uncertainty_by_mode` | `⟨TBD⟩` (заглушка JSON) | `reports/viz/sprint2/data/15_uncertainty_by_mode.json` (отсутствует) |
| S7 | KPI: выигрыш `by_beacon` (офлайн / онлайн) | `13.6×` / `11.6×` (`13.60x` / `11.60x`) | `reports/phase1/phase1_report.md` |
| S7 | KPI: выигрыш `by_geometry_extrap` (офлайн) | `12.8×` (`12.81x`) | `reports/phase1/phase1_report.md` |
| S7 | Ошибка 1 нТл `[1.05, 3.0)` (диполь / офлайн / онлайн) | `92.4 мм` / `6.8 мм` / `8.0 мм` | `reports/phase1/phase1_report.md` |
| S7 | Макс. ошибка масштабной ковариантности | `3.24e-8` | `reports/phase1/phase1_report.md` |
| S7 | Графики `s07_fleet_*` | `⟨TBD⟩` (заглушки JSON) | `reports/viz/sprint2/data/14_fleet_*.json` (отсутствуют) |
| A1 | График и таблица Gate 0 | `345.4→268.4 мм`, `l=3: 46.76%`, `l=5: 23.75%`, `l=7: 13.49%` | `reports/gate0/gate0_report.md` |
| A3 | Ковариантность масштаба | `3.24e-8 < 1e-5` | `reports/phase1/phase1_report.md` |
| A5 | Проверка $B_0 \pm 1\%$ | `≤ 1.0000` | `reports/phase1/phase1_report.md` |
| A6 | Время обучения на CPU | `59.2 с` (`33.5 с` + `25.7 с`), 240 / 320 траекторий | `reports/phase1/phase1_report.md` |
| A11 | Таблица сравнения офлайн / онлайн | `6.79` / `7.97 мм` (`by_beacon`); `13.57` / `27.22 мм` (`extrap`) | `reports/phase1/phase1_report.md` |

## 3. Список всех заглушек `⟨TBD⟩` и как их заменить реальными данными

В переданном архиве отсутствовали сгенерированные кэши `reports/viz/sprint1/data/*`, `reports/viz/sprint2/data/*` и CSV-логи `ml_proto` (а `torch` не установлен в окружении сборки). Поэтому для соответствующих графиков созданы валидные заглушки с маркировкой `⟨TBD⟩`:

1. **Графики Sprint 1/2** (`s02_dipole_near_zone`, `s06_uncertainty_by_mode`, `s07_fleet_err_vs_rho`, `s07_fleet_err_vs_aspect`, `a04_*`, `a05_*`, `a06_*`, `a07_*`, `a08_*`, `a10_*`, `s01_traj_3d.svg`, `a08_traj_3d_alt.svg`):
   - Запустите в локальном окружении проекта с установленным PyTorch:
     ```bash
     python3 scripts/collect_viz_sprint1.py
     python3 scripts/collect_viz_sprint2.py
     ```
2. **Графики и KPI первой попытки CatBoost** (`s03_legacy_distance_bins`, `s03_legacy_error_dist`, `⟨TBD: прогон CatBoost⟩` на S3 и A2):
   - Положите `distance_bins.csv` и `test_predictions.csv` в `ml_proto/` (или укажите их путь в `scripts/prepare_presentation_data.py`), и впишите точный процент ухудшения без шума в `presentation/src/slides/s03_first_attempt.typ`.
3. **Пересборка презентации**:
   ```bash
   ./presentation/compile.zsh
   ```
