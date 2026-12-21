#import "_common.typ": *
#let render-noise(width: 100%, height: 7.8cm) = plot-from-json("../../data/a05_noise_sweep.json", width: width, height: height, xlabel-override: "Шум σ (нТл)", ylabel-override: "Ошибка (мм)")
#let render-b0(width: 100%, height: 7.8cm) = plot-from-json("../../data/a05_b0_mismatch.json", width: width, height: height, xlabel-override: "Отклонение B₀ (%)", ylabel-override: "Ошибка (мм)")
