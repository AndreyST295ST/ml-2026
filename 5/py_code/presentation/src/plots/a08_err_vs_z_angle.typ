#import "_common.typ": *
#let render-plot(width: 100%, height: 8.2cm) = plot-from-json("../../data/a08_err_vs_z_angle.json", width: width, height: height, xlabel-override: "Полярный угол θ (°)", ylabel-override: "Ошибка (мм)")
