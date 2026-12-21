#import "_common.typ": *
#let render-plot(width: 100%, height: 8.8cm) = plot-from-json(
  "../../data/s07_fleet_err_vs_aspect.json",
  width: width,
  height: height,
  xlabel-override: "Отношение сторон L / 2R",
  ylabel-override: "Ошибка позиции (мм)",
)
