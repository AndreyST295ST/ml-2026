#import "_common.typ": *
#let render-plot(width: 100%, height: 9.0cm) = plot-from-json(
  "../../data/s03_legacy_distance_bins.json",
  width: width,
  height: height,
  xlabel-override: "Диапазон расстояний",
  ylabel-override: "Средняя ошибка (мм)",
)
