#import "_common.typ": *
#let render-plot(width: 100%, height: 8.5cm) = plot-from-json("../../data/a10_far_field_decay.json", width: width, height: height, xlabel-override: "Дальность ρ = r / s", ylabel-override: "Поправка |r̂ - r_dip| (мм)")
