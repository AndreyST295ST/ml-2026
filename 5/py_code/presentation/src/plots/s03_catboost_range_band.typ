#import "@preview/lilaq:0.2.0" as lq
#import "../theme.typ": *

#let _data-path = "../../data/s03_catboost_range_band.json"

#let _series-color(key) = {
  if key == "dipole" { col-dipole }
  else if key == "ml_on" { col-ml-on }
  else if key == "catboost_alt" { rgb("#DC2626") }
  else { col-navy }
}

#let render-plot(width: 10.4cm, height: 4.9cm) = {
  let d = json(_data-path)
  let r-max = d.train_r_max_m

  let bands = d.series.map(s => {
    let col = _series-color(s.key)
    lq.fill-between(
      s.x,
      s.p10,
      y2: s.p90,
      fill: col.transparentize(84%),
      stroke: none,
    )
  })

  let medians = d.series.map(s => {
    let col = _series-color(s.key)
    let st = if s.key == "catboost_alt" {
      (paint: col, thickness: 2.0pt, dash: "dashed")
    } else {
      (paint: col, thickness: 2.0pt)
    }
    lq.plot(
      s.x,
      s.p50,
      stroke: st,
      mark: none,
      label: s.label,
    )
  })

  set text(size: 10pt)
  align(center)[
    #lq.diagram(
      width: width,
      height: height,
      yscale: "log",
      xlabel: [Дальность $|r|$, м],
      ylabel: [Ошибка, мм (p10–p90)],
      legend: (position: top + left, fill: white.transparentize(10%), stroke: 0.5pt + col-border),
      ..bands,
      ..medians,
      lq.vlines(
        r-max,
        line: (paint: col-muted, thickness: 1.3pt, dash: "dashed"),
        label: [граница обуч.],
      ),
    )
  ]
}
