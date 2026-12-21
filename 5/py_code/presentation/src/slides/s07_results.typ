#import "../theme.typ": *
#import "../plots/s07_fleet_err_vs_rho.typ" as p_rho
#import "../plots/s07_fleet_err_vs_aspect.typ" as p_asp

== Результаты на новых маяках

#grid(
  columns: (48%, 48%),
  gutter: 14pt,
  visual-frame(
    p_rho.render-plot(width: 100%, height: 5.8cm),
    note: [Медианная ошибка по дальности (новые маяки, шум 1 нТл)],
  ),
  visual-frame(
    p_asp.render-plot(width: 100%, height: 5.8cm),
    note: [Устойчивость при разном отношении сторон катушки],
  ),
)

#v(6pt)
#grid(
  columns: (24%, 24%, 24%, 24%),
  gutter: 8pt,
  kpi-box("13.6×", "выигрыш офлайн (новые маяки)", accent: col-ml-off),
  kpi-box("11.6×", "выигрыш онлайн (новые маяки)", accent: col-ml-on),
  kpi-box("12.8×", "экстраполяция геометрии (офлайн)", accent: col-oracle),
  kpi-box("100%", "сходимость (против 49–71% у диполя)", accent: col-navy),
)
