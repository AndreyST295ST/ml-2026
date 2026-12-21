#import "_common.typ": *
#let render-p1(width: 100%, height: 7.8cm) = plot-from-json("../../data/a07_fleet_p1_parity.json", width: width, height: height, xlabel-override: "Истинный p₁", ylabel-override: "Оценка p̂₁")
#let render-dp2(width: 100%, height: 7.8cm) = plot-from-json("../../data/a07_fleet_dp2_parity.json", width: width, height: height, xlabel-override: "Истинный δp₂", ylabel-override: "Оценка δp̂₂")
