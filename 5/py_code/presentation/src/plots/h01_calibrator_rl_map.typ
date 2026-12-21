#import "@preview/lilaq:0.2.0" as lq
#import "../theme.typ": *

#let _data-path = "../../data/s07_calibrator_rl_map.json"

#let summary() = {
  let d = json(_data-path)
  d.summary
}

#let render-plot(
  width: 10.2cm,
  height: 5.4cm,
  match-catboost-scale: true,
) = {
  let d = json(_data-path)
  let xs = d.r_mm
  let ys = d.l_mm
  let z = d.log10_ml_rms_mm

  let vmin = if match-catboost-scale { -1.0 } else { d.colorbar.vmin_log10 }
  let vmax = if match-catboost-scale { 1.0 } else { d.colorbar.vmax_log10 }
  let cb-ticks = if match-catboost-scale {
    ((-1.0, [0.1 мм]), (0.0, [1 мм]), (1.0, [10 мм]))
  } else {
    d.colorbar.ticks.map(t => (t.val, [#t.label]))
  }

  // Та же палитра (YlOrRd), что и на карте CatBoost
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

  // Линия нулевого октуполя: L = sqrt(3) * R  <=>  L / (2R) = sqrt(3)/2 ≈ 0.866
  let k-opt = calc.sqrt(3)
  let r-lo = calc.max(xs.first(), ys.first() / k-opt)
  let r-hi = calc.min(xs.last(), ys.last() / k-opt)
  let opt-line = lq.plot(
    (r-lo, r-hi),
    (r-lo * k-opt, r-hi * k-opt),
    stroke: (paint: rgb("#1E3A8A"), thickness: 1.6pt, dash: "dashed"),
    mark: none,
    label: [$L\/(2R) = sqrt(3)\/2$ ($p_1 = 0$)],
  )

  let layers = if has-contour { (cm, c-line, opt-line) } else { (cm, opt-line) }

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
