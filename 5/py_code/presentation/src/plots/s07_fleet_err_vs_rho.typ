#import "_common.typ": *
#let render-plot(width: 100%, height: 8.8cm) = plot-from-json(
  "../../data/s07_fleet_err_vs_rho.json",
  width: width,
  height: height,
  xlabel-override: "Дальность ρ = r / s",
  ylabel-override: "Медианная ошибка (мм)",
)
