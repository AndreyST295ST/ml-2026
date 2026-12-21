#import "_common.typ": *
#let render-plot(width: 100%, height: 9.0cm) = plot-from-json(
  "../../data/s06_uncertainty_by_mode.json",
  width: width,
  height: height,
  xlabel-override: "Режим траектории",
)
