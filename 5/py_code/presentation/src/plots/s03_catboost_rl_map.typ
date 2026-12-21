#import "@preview/lilaq:0.2.0" as lq
#import "../theme.typ": *

#let _data-path = "../../data/s03_catboost_rl_map.json"

#let summary() = {
  let d = json(_data-path)
  d.summary
}

#let render-plot(width: 9.2cm, height: 4.9cm) = {
  let d = json(_data-path)
  let xs = d.r_mm
  let ys = d.l_mm
  let z = d.log10_ml_rms_mm
  let tp = d.train_point

  let vmin = d.colorbar.vmin_log10
  let vmax = d.colorbar.vmax_log10
  let cb-ticks = d.colorbar.ticks.map(t => (t.val, [#t.label]))

  // Последовательная палитра (YlOrRd): малая ошибка -> высокая ошибка
  let seq-cmap = (
    rgb("#FFFBEB"),
    rgb("#FDE68A"),
    rgb("#FB923C"),
    rgb("#DC2626"),
    rgb("#7F1D1D"),
  )

  let cm = lq.colormesh(
    xs,
    ys,
    z,
    map: seq-cmap,
    min: vmin,
    max: vmax,
    interpolation: "smooth",
  )

  let c-level = d.contour.log10_mm
  let has-contour = c-level > vmin and c-level < vmax

  let c-line = lq.contour(
    xs,
    ys,
    z,
    levels: (c-level,),
    stroke: 1.8pt + rgb("#111827"),
    label: [граница #d.contour.label],
  )

  let train-mark = lq.scatter(
    (tp.r_mm,),
    (tp.l_mm,),
    mark: "o",
    size: 7pt,
    color: rgb("#111827"),
    stroke: 1.4pt + white,
    label: [обуч. маяк],
  )

  let layers = if has-contour { (cm, c-line, train-mark) } else { (cm, train-mark) }

  set text(size: 10pt)
  align(center)[
    #grid(
      columns: (auto, auto),
      gutter: 6pt,
      align: (left + top, left + top),
      lq.diagram(
        width: width,
        height: height,
        xlabel: [Радиус катушки $R$, мм],
        ylabel: [Длина $L$, мм],
        legend: (position: top + left, fill: white.transparentize(12%), stroke: 0.5pt + col-border),
        ..layers,
      ),
      lq.diagram(
        width: 0.42cm,
        height: height,
        xaxis: (ticks: none),
        yaxis: (
          position: right,
          mirror: (:),
          ticks: cb-ticks,
        ),
        grid: none,
        ylim: (vmin, vmax),
        lq.rect(
          0%,
          0%,
          width: 100%,
          height: 100%,
          fill: gradient.linear(..seq-cmap, angle: -90deg),
        ),
      ),
    )
  ]
}
