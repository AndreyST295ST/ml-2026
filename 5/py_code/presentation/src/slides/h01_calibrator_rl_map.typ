#import "../theme.typ": *
#import "../plots/h01_calibrator_rl_map.typ" as p_cal_map

== Обобщение по геометрии маяка: модель-калибратор

#let s = p_cal_map.summary()

#v(4pt)
#grid(
  columns: (56%, 42%),
  gutter: 14pt,
  visual-frame(
    p_cal_map.render-plot(width: 10.2cm, height: 5.4cm, match-catboost-scale: true),
    note: [Ошибка калибратора (RMS, мм) в пространстве $(R, L)$ при $B_0 = "const"$, $sigma = 0$, $rho >= 1.05$],
  ),
  [
    #v(4pt)
    *Протокол оценки:*
    - Для каждой пары $(R, L)$ калибратор настраивается на одной богатой траектории ($rho >= 1.05$)
    - Затем с замороженной калибровкой оценивается на том же диагональном луче, что и CatBoost

    #v(8pt)
    *Ключевые метрики по сетке:*
    - Медианная ошибка: *#s.median_ml_rms_mm мм* (от #s.min_ml_rms_mm до #s.max_ml_rms_mm мм)
    - Ошибка ниже 1 мм в *#calc.round(100.0 - s.above_contour_pct, digits: 1)%* ячеек сетки
    - Нет «островка» вокруг одного маяка — модель адаптируется к новым $(R, L)$

    #v(8pt)
    #text(size: 8.5pt, fill: luma(90))[
      Примечание: карта калибратора посчитана для скрещённых катушек (`CrossedSolenoids`), карта CatBoost на слайде 2 — для одиночного соленоида (`Solenoid`).
    ]
  ],
)
