
#import "../theme.typ": *
// --- Общий движок для обоих графиков ---

#let _fmt(v) = str(calc.round(v, digits: 1))

#let _make-frame(xs, ys, w, h, pad-lo: 0.08, pad-hi: 0.10) = {
  let xmin = calc.min(..xs)
  let xmax = calc.max(..xs)
  let ymin = calc.min(..ys)
  let ymax = calc.max(..ys)

  let dx = calc.max(xmax - xmin, 1e-6)
  let dy = calc.max(ymax - ymin, 1e-6)

  let x0 = xmin - pad-lo * dx
  let x1 = xmax + pad-hi * dx
  let y0 = ymin - pad-lo * dy
  let y1 = ymax + pad-hi * dy

  (
    x0: x0, x1: x1, y0: y0, y1: y1,
    pt: (x, y) => (
      (x - x0) / (x1 - x0) * w,
      (y - y0) / (y1 - y0) * h,
    ),
  )
}

#let _draw-axes(
  draw,
  frame,
  w,
  h,
  xlabel: [],
  ylabel: [],
  xticks: (),
  yticks: (),
  projections: (),
  bg: none,
) = {
  let pt = frame.pt

  if bg != none {
    draw.rect((0, 0), (w, h), fill: bg, stroke: none)
  }

  // Тонкие проекции ключевых точек на оси
  let proj-stroke = (paint: col-muted.transparentize(65%), thickness: 0.6pt, dash: "densely-dotted")
  for (x, y) in projections {
    let p = pt(x, y)
    draw.line((p.at(0), 0), p, stroke: proj-stroke)
    draw.line((0, p.at(1)), p, stroke: proj-stroke)
  }

  // Оси со стрелками
  let ext = 0.35
  draw.line((0, 0), (w + ext, 0), mark: (end: ">"), stroke: 1.1pt + col-muted)
  draw.line((0, 0), (0, h + ext), mark: (end: ">"), stroke: 1.1pt + col-muted)

  // Подпись оси X — чуть выше стрелки, чтобы не наезжать на риски снизу
  draw.content((w + ext, 0.12), anchor: "south-east", text(size: 10pt, xlabel))
  draw.content((-0.08, h + ext), anchor: "north-east", text(size: 10pt, ylabel))

  // Риски и подписи значений на X и Y
  for (x, lbl) in xticks {
    let cx = pt(x, frame.y0).at(0)
    draw.line((cx, -0.09), (cx, 0.09), stroke: 0.9pt + col-muted)
    draw.content((cx, -0.14), anchor: "north", text(size: 8.5pt, fill: col-muted, lbl))
  }
  for (y, lbl) in yticks {
    let cy = pt(frame.x0, y).at(1)
    draw.line((-0.09, cy), (0.09, cy), stroke: 0.9pt + col-muted)
    draw.content((-0.14, cy), anchor: "east", text(size: 8.5pt, fill: col-muted, lbl))
  }
}

#let _curve-label-pose(pt, f, x, dx, offset-cm) = {
  let p0 = pt(x - dx, f(x - dx))
  let p1 = pt(x + dx, f(x + dx))
  let vx = p1.at(0) - p0.at(0)
  let vy = p1.at(1) - p0.at(1)
  let len = calc.max(calc.sqrt(vx * vx + vy * vy), 1e-6)
  let ux = vx / len
  let uy = vy / len
  let p = pt(x, f(x))
  (
    pos: (p.at(0) + uy * offset-cm, p.at(1) - ux * offset-cm),
    angle: calc.atan2(ux, uy),
  )
}

// --- Левый график: пространство (R, L) ---

#let octupole-rl-plot(
  w: 7.4,
  h: 4.5,
  ax: 0.8,
  bx: 7.0,
  f: x => calc.sqrt(4 + 0.55 * x * x),
  pad: 0.08,
  tick-mode: "values",
  show-projections: true,
  curve-label-t: 0.62,
) = box(
  width: 100%,
  fill: col-bg-soft,
  stroke: 0.8pt + col-border,
  radius: 5pt,
  inset: 8pt,
)[
  #align(center)[
    #text(size: 13pt, weight: "bold", fill: col-dipole)[
      Пространство $(R, L)$: кривая одинакового октуполя
    ]
    #v(2pt)
    #cetz.canvas(length: 1cm, {
      import cetz.draw as draw

      let ay = f(ax)
      let by = f(bx)
      let mx = (ax + bx) / 2
      let my = (ay + by) / 2
      let cy = f(mx)

      let n = 48
      let x-end = bx + 0.05 * (bx - ax)
      let raw-xs = range(n + 1).map(i => ax + (x-end - ax) * i / n)
      let raw-ys = raw-xs.map(f)

      let frame = _make-frame(
        raw-xs + (ax, bx, mx),
        raw-ys + (ay, by, my),
        w,
        h,
        pad-lo: pad,
        pad-hi: calc.max(pad, 0.08),
      )
      let pt = frame.pt

      let xticks = if tick-mode == "symbols" {
        ((ax, $R_A$), (mx, $R_M$), (bx, $R_B$))
      } else {
        ((ax, _fmt(ax)), (mx, _fmt(mx)), (bx, _fmt(bx)))
      }
      let yticks = if tick-mode == "symbols" {
        ((ay, $L_A$), (my, $L_M$), (by, $L_B$))
      } else {
        ((ay, _fmt(ay)), (my, _fmt(my)), (by, _fmt(by)))
      }

      _draw-axes(
        draw, frame, w, h,
        xlabel: $R$,
        ylabel: $L$,
        xticks: xticks,
        yticks: yticks,
        projections: if show-projections { ((ax, ay), (mx, my), (bx, by)) } else { () },
      )

      let A = pt(ax, ay)
      let B = pt(bx, by)
      let M = pt(mx, my)
      let C = pt(mx, cy)
      let err-mid = (M.at(0), (M.at(1) + C.at(1)) / 2)

      // Кривая и хорда
      let curve-pts = raw-xs.zip(raw-ys).map(((x, y)) => pt(x, y))
      draw.line(..curve-pts, stroke: (paint: col-oracle, thickness: 2pt, dash: "dashed"))
      draw.line(A, B, stroke: (paint: col-dipole, thickness: 1.5pt, dash: "dotted"))

      // Подпись вдоль кривой (в свободной зоне под правой частью кривой)
      let lx = ax + curve-label-t * (bx - ax)
      let pose = _curve-label-pose(pt, f, lx, 0.02 * (bx - ax), 0.18)
      draw.content(
        pose.pos,
        angle: pose.angle,
        anchor: "north",
        text(size: 8.8pt, fill: col-oracle, weight: "bold")[кривая равного октуполя],
      )

      // Точки A и B
      for (p, name) in ((A, $A$), (B, $B$)) {
        draw.circle(p, radius: 0.11, fill: col-navy, stroke: none)
        draw.content(p, anchor: "north-west", padding: 0.12, text(size: 9.5pt, weight: "bold", fill: col-navy, name))
      }

      // Простой пунктир между M и C вместо стрелок
      draw.line(
        C,
        (rel: (0, -0.10), to: M),
        stroke: (paint: col-dipole, thickness: 1.5pt, dash: (2.5pt, 1.8pt)),
      )

      // Маркер-треугольник среднего M
      draw.line(
        (rel: (0, 0.18), to: M),
        (rel: (-0.15, -0.10), to: M),
        (rel: (0.15, -0.10), to: M),
        close: true,
        fill: col-dipole,
        stroke: none,
      )

      // Обе выноски над линиями, разнесены по высоте и не пересекаются
      let lbl-dipole(body) = text(size: 9pt, weight: "bold", fill: col-dipole, body)

      // 1. «Среднее в (R, L)» — слева от M, над хордой
      let avg-y = calc.min(h - 0.85, M.at(1) + 0.55)
      draw.content((0.25, avg-y), name: "lbl-avg", anchor: "west", lbl-dipole[Среднее в $(R, L)$])
      draw.line("lbl-avg.east", (rel: (-0.14, 0.12), to: M), stroke: 0.8pt + col-dipole)

      // 2. «уход с кривой» — в самом верху над линиями, выноска идёт справа от треугольника M
      draw.content(
        (M.at(0) - 0.15, h - 0.02),
        name: "lbl-err",
        anchor: "north",
        lbl-dipole[уход с кривой ($Delta p_1 != 0$)],
      )
      draw.line(
        (rel: (-0.55, 0), to: "lbl-err.south-east"),
        (rel: (0.10, 0), to: err-mid),
        stroke: 0.8pt + col-dipole,
      )
    })
  ]
]

// --- Правый график: канонические координаты (u, v) = (R^2, L^2) / r0^2 ---

#let octupole-uv-plot(
  w: 7.4,
  h: 4.5,
  ax: 0.8,
  bx: 7.0,
  f: x => calc.sqrt(4 + 0.55 * x * x),
  r0: 1.0,
  pad: 0.08,
  tick-mode: "values",
  show-projections: true,
  line-label: [прямая $v - 3u = p_1$],
) = box(
  width: 100%,
  fill: col-bg-soft,
  stroke: 0.8pt + col-border,
  radius: 5pt,
  inset: 8pt,
)[
  #align(center)[
    #text(size: 13pt, weight: "bold", fill: col-oracle)[
      Пространство $(u, v) = (R^2, L^2) \/ r_0^2$: прямая линия
    ]
    #v(2pt)
    #cetz.canvas(length: 1cm, {
      import cetz.draw as draw

      let to-uv(x) = ((x / r0) * (x / r0), (f(x) / r0) * (f(x) / r0))
      let (ua, va) = to-uv(ax)
      let (ub, vb) = to-uv(bx)
      let (um, vm) = ((ua + ub) / 2, (va + vb) / 2)

      let du = ub - ua
      let dv = vb - va
      let u-lo = ua - 0.03 * du
      let v-lo = va - 0.03 * dv
      let u-hi = ub + 0.05 * du
      let v-hi = vb + 0.05 * dv

      let frame = _make-frame(
        (u-lo, u-hi),
        (v-lo, v-hi),
        w,
        h,
        pad-lo: pad,
        pad-hi: calc.max(pad, 0.08),
      )
      let pt = frame.pt

      let xticks = if tick-mode == "symbols" {
        ((ua, $u_A$), (um, $u_M$), (ub, $u_B$))
      } else {
        ((ua, _fmt(ua)), (um, _fmt(um)), (ub, _fmt(ub)))
      }
      let yticks = if tick-mode == "symbols" {
        ((va, $v_A$), (vm, $v_M$), (vb, $v_B$))
      } else {
        ((va, _fmt(va)), (vm, _fmt(vm)), (vb, _fmt(vb)))
      }

      _draw-axes(
        draw, frame, w, h,
        xlabel: $u = (R\/r_0)^2$,
        ylabel: $v$,
        xticks: xticks,
        yticks: yticks,
        projections: if show-projections { ((ua, va), (um, vm), (ub, vb)) } else { () },
        bg: col-oracle.transparentize(90%),
      )

      let A = pt(ua, va)
      let B = pt(ub, vb)
      let M = pt(um, vm)

      // Прямая равного октуполя
      draw.line(pt(u-lo, v-lo), pt(u-hi, v-hi), stroke: (paint: col-oracle, thickness: 2pt, dash: "dashed"))

      // Подпись вдоль прямой
      let p-start = pt(ua, va)
      let p-end = pt(ub, vb)
      let ang = calc.atan2(p-end.at(0) - p-start.at(0), p-end.at(1) - p-start.at(1))
      let lbl-pos = pt(ua + 0.26 * du, va + 0.26 * dv)
      draw.content(
        (lbl-pos.at(0) - 0.12, lbl-pos.at(1) + 0.24),
        angle: ang,
        anchor: "south",
        text(size: 8.8pt, fill: col-oracle, weight: "bold", line-label),
      )

      // Точки A и B
      for (p, name) in ((A, $A$), (B, $B$)) {
        draw.circle(p, radius: 0.11, fill: col-navy, stroke: none)
        draw.content(p, anchor: "north-west", padding: 0.12, text(size: 9.5pt, weight: "bold", fill: col-navy, name))
      }

      // Квадратный маркер середины M строго на прямой
      let s = 0.13
      draw.rect((M.at(0) - s, M.at(1) - s), (M.at(0) + s, M.at(1) + s), fill: col-oracle, stroke: none)

      // Выноска
      draw.content(
        (M.at(0) + 0.65, calc.max(0.85, M.at(1) - 0.75)),
        name: "lbl-uv",
        anchor: "north-west",
        align(center, text(size: 9pt, weight: "bold", fill: col-oracle)[
          Среднее в $(u, v)$ \ строго на прямой ($Delta p_1 = 0$)
        ]),
      )
      draw.line("lbl-uv.north-west", (rel: (0.14, -0.14), to: M), stroke: 0.9pt + col-oracle)
    })
  ]
]
