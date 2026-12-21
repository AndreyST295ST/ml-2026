#import "../theme.typ": *
#import "../plots/s03_legacy_distance_bins.typ" as p_bins

== A2. Провал поправки координат (CatBoost)

#grid(
  columns: (54%, 44%),
  gutter: 14pt,
  visual-frame(
    p_bins.render-plot(width: 100%, height: 6.8cm),
    note: [Ошибка по дистанциям: CatBoost-поправка против диполя],
  ),
  [
    - Целевая переменная $Delta r_t = r_t - r_("dip")(y_t)$ зависит от траектории и маяка
    - Признаки содержали абсолютные величины поля, выдающие размер катушки
    - Без шума поправка портила точную физику (#tbd("CSV прогона CatBoost"))
    - На новых маяках модель не обобщалась и переобучалась на шум
  ],
)
