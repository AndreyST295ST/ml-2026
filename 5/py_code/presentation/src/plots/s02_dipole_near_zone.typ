#import "_common.typ": *
#let render-plot(width: 100%, height: 6.8cm) = plot-from-json(
  "../../data/s02_dipole_near_zone.json",
  width: width,
  height: height,
  xlabel-override: "Нормированное расстояние ρ = r / s",
  ylabel-override: "Ошибка позиции (мм)",
  show-p95: true,
)
