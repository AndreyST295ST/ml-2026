#import "../theme.typ": *
#import "../plots/s03_catboost_rl_map.typ" as p_map
#import "../plots/s03_catboost_range_band.typ" as p_band

== Первая попытка: покадровая поправка (CatBoost)

#v(4pt)
#grid(
  columns: (49%, 49%),
  gutter: 12pt,
  visual-frame(
    p_map.render-plot(width: 9.2cm, height: 5.0cm),
    note: [Ошибка CatBoost (RMS, мм) в пространстве $(R, L)$ при $B_0 = "const"$],
  ),
  visual-frame(
    p_band.render-plot(width: 10.4cm, height: 5.0cm),
    note: [Коридоры p10–p90 и медиана по дальности ($B_0 = "const"$)],
  ),
)

#v(8pt)
- Работает лишь в узком островке вокруг обучающего маяка на дальности до 1.5 м
- При смене $(R, L)$ или экстраполяции по дальности результат ухудшается
