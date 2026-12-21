#import "../theme.typ": *
#import "../plots/a04_stress_plots.typ" as p_a04

== A4. Стресс-тесты геометрии маяка

#grid(
  columns: (32%, 32%, 32%),
  gutter: 10pt,
  visual-frame(p_a04.render-sz(width: 100%, height: 5.8cm), note: [Смещение катушек по оси z]),
  visual-frame(p_a04.render-nonorth(width: 100%, height: 5.8cm), note: [Отклонение угла от 90°]),
  visual-frame(p_a04.render-asym(width: 100%, height: 5.8cm), note: [Асимметрия катушек 4P]),
)
