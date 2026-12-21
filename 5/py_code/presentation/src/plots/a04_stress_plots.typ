#import "_common.typ": *
#let render-sz(width: 100%, height: 7.5cm) = plot-from-json("../../data/a04_sz_offset.json", width: width, height: height, xlabel-override: "Смещение z (мм)", ylabel-override: "Ошибка (мм)")
#let render-nonorth(width: 100%, height: 7.5cm) = plot-from-json("../../data/a04_non_orthogonality.json", width: width, height: height, xlabel-override: "Неортогональность (°)", ylabel-override: "Ошибка (мм)")
#let render-asym(width: 100%, height: 7.5cm) = plot-from-json("../../data/a04_coil_asymmetry_4p.json", width: width, height: height, xlabel-override: "Асимметрия (4P)", ylabel-override: "Ошибка (мм)")
