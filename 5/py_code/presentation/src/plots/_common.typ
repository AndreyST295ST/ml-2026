// Общий модуль графиков на базе @preview/lilaq
#import "@preview/lilaq:0.2.0" as lq
#import "../theme.typ": *

#let label-ru-map = (
  "Dipole": "Диполь",
  "ML Online": "ML онлайн",
  "ML Offline": "ML офлайн",
  "Causal EKF": "Фильтр Калмана (EKF)",
  "Oracle LM": "Эталон (точные R, L)",
  "Oracle 2P": "Эталон (точные R, L)",
  "Oracle (точные R, L)": "Эталон (точные R, L)",
  "ML Calibrated": "ML-калибратор",
  "ML Online (дальняя зона [5, 15])": "ML онлайн (дальняя зона)",
  "Искажённые 1.5x (R, L)": "Искажённая геометрия 1.5×",
  "train_nll": "Обучение (NLL)",
  "val_nll": "Валидация (NLL)",
  "Гейт g_p1": "Доверие по октуполю (w₁)",
  "Гейт g_dp2": "Доверие по 5-му порядку (w₂)",
  "Уверенность conf": "Общая уверенность",
  "Значение гейта / уверенности": "Вес доверия / уверенность",
  "rich": "Богатая",
  "straight": "Прямая",
  "local_short": "Короткая",
  "far_only": "Дальняя",
  "near_axis": "Около оси",
  "Теория |(1 + delta)^(1/3) - 1|": "Теория |(1 + δ)^(1/3) − 1|",
)

#let tr-label(s) = {
  if s in label-ru-map { label-ru-map.at(s) } else { s }
}

#let series-stroke(key) = {
  let col = series-color(key)
  if key == "ml_offline" or key == "oracle" or key == "ml_online_far" {
    (paint: col, thickness: 1.8pt, dash: "dashed")
  } else if key == "ekf" {
    (paint: col, thickness: 1.8pt, dash: "dash-dotted")
  } else {
    (paint: col, thickness: 2.0pt)
  }
}

#let responsive-diagram(
  width: 100%,
  height: 9.0cm,
  ..args,
) = {
  box(width: width)[
    #layout(size => {
      let plot-w = if type(width) == length {
        calc.max(3.5cm, width * 0.78)
      } else {
        calc.max(3.5cm, size.width * 0.78)
      }
      set text(size: 10pt)
      lq.diagram(
        width: plot-w,
        height: height,
        ..args,
      )
    })
  ]
}

#let plot-from-json(
  json-path,
  width: 100%,
  height: 9.5cm,
  xlabel-override: none,
  ylabel-override: none,
  legend-pos: top + right,
  show-p95: false,
  extra: (),
) = {
  let d = json(json-path)
  let xs = d.x
  let xl = tr-label(if xlabel-override != none { xlabel-override } else { d.xlabel })
  let yl = tr-label(if ylabel-override != none { ylabel-override } else { d.ylabel })
  let xsc = if "xscale" in d { d.xscale } else { "linear" }
  let ysc = if "yscale" in d { d.yscale } else { "linear" }
  let ptype = d.at("plot_type", default: "line")
  let cats = d.at("categories", default: none)

  let curves = ()
  for s in d.series {
    let sx = s.at("x", default: xs)
    let yhi = s.at("y_hi", default: none)
    let slbl = tr-label(s.label)
    if ptype == "scatter" {
      curves.push(lq.plot(
        sx,
        s.y,
        stroke: none,
        mark: "o",
        color: series-color(s.key),
        label: slbl,
      ))
    } else if cats != none {
      curves.push(lq.plot(
        sx,
        s.y,
        mark: "o",
        stroke: series-stroke(s.key),
        label: slbl,
      ))
    } else {
      let main-lbl = if show-p95 and yhi != none { slbl + " (медиана p50)" } else { slbl }
      curves.push(lq.plot(
        sx,
        s.y,
        mark: none,
        stroke: series-stroke(s.key),
        label: main-lbl,
      ))
      if show-p95 and yhi != none {
        curves.push(lq.plot(
          sx,
          yhi,
          mark: none,
          stroke: (paint: series-color(s.key), thickness: 1.5pt, dash: "dashed"),
          label: slbl + " (95-й перцентиль)",
        ))
      }
    }
  }

  let xaxis-cfg = if cats != none {
    (ticks: cats.enumerate().map(((i, c)) => (i, text(size: 8.5pt)[#tr-label(c)])))
  } else {
    (:)
  }

  box(width: width)[
    #responsive-diagram(
      width: 100%,
      height: height,
      xlabel: [#xl],
      ylabel: [#yl],
      xscale: xsc,
      yscale: ysc,
      xaxis: xaxis-cfg,
      legend: (position: legend-pos),
      ..curves,
      ..extra,
    )
    #if d.at("is_placeholder", default: false) [
      #v(-0.4em)
      #align(right)[#tbd("заполнить данными " + d.at("source", default: ""))]
    ]
  ]
}
