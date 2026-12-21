#import "_common.typ": *
#let render-plot(width: 100%, height: 9.0cm) = plot-from-json(
  "../../data/s03_legacy_error_dist.json",
  width: width,
  height: height,
  xlabel-override: "Ошибка (мм)",
  ylabel-override: "Доля кадров",
)
