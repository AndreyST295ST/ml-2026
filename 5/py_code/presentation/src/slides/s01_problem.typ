#import "../theme.typ": *
#import "../plots/s02_dipole_near_zone.typ" as p_s02



#let multipole-diagram(scale: 0.96cm, step: 3.15, rad: 1.85) = box(
  width: 100%,
  fill: col-bg-soft,
  stroke: 0.7pt + col-border,
  radius: 5pt,
  inset: (x: 8pt, y: 6pt),
)[
  #align(center)[
    #cetz.canvas(length: scale, {
      import cetz.draw: *

      let p1(x) = x
      let p3(x) = 0.5 * (5 * calc.pow(x, 3) - 3 * x)
      let p5(x) = 0.125 * (63 * calc.pow(x, 5) - 70 * calc.pow(x, 3) + 15 * x)

      let draw-lobe(cx, cy, r, fn, col) = {
        let n = 144
        let pos-pts = ()
        let neg-pts = ()
        for i in range(n + 1) {
          let a = i * 360deg / n
          let v = fn(calc.cos(a))
          let rp = calc.max(0.0, v) * r
          let rn = calc.max(0.0, -v) * r
          pos-pts.push((cx + rp * calc.sin(a), cy + rp * calc.cos(a)))
          neg-pts.push((cx + rn * calc.sin(a), cy + rn * calc.cos(a)))
        }
        line(
          (cx, cy - r * 1.05),
          (cx, cy + r * 1.05),
          stroke: (paint: col-muted.transparentize(65%), thickness: 0.5pt, dash: "dotted"),
        )
        line(..neg-pts, close: true, fill: col.transparentize(78%), stroke: 0.85pt + col)
        line(..pos-pts, close: true, fill: col.transparentize(38%), stroke: 0.85pt + col)
      }

      let x1 = 1.9
      let x2 = x1 + step
      let x3 = x1 + 2 * step
      let x-dots = x3 + step * 0.48

      content((0.0, 0), text(size: 11pt, weight: "bold", fill: col-navy)[$arrow(B) =$])

      let items = (
        (x: x1, fn: p1, col: col-oracle, top: [диполь ($l=1$)], bot: [$prop r^(-3)$]),
        (x: x2, fn: p3, col: col-dipole, top: [октуполь ($l=3$)], bot: [$prop r^(-5)$]),
        (x: x3, fn: p5, col: col-dipole, top: [32-поль ($l=5$)], bot: [$prop r^(-7)$]),
      )

      for it in items {
        draw-lobe(it.x, 0, rad, it.fn, it.col)
        content((it.x, rad + 0.34), text(size: 9.2pt, weight: "bold", fill: it.col, it.top))
        content((it.x, -rad - 0.30), text(size: 9pt, fill: col-muted, it.bot))
      }

      content((x1 + step / 2, 0), text(size: 11.5pt, weight: "bold", fill: col-muted)[$+$])
      content((x2 + step / 2, 0), text(size: 11.5pt, weight: "bold", fill: col-muted)[$+$])
      content((x-dots, 0), text(size: 10.5pt, weight: "bold", fill: col-muted)[$+ dots$])

      // Скобка под высшими гармониками
      let by = -rad - 0.62
      let bx0 = x2 - 0.95
      let bx1 = x-dots + 0.45
      line(
        (bx0, by + 0.14),
        (bx0, by),
        (bx1, by),
        (bx1, by + 0.14),
        stroke: 1.1pt + col-dipole,
      )
      content(
        ((bx0 + bx1) / 2, by - 0.28),
        text(size: 9.2pt, weight: "bold", fill: col-dipole)[
          искажение вблизи (зависят от $R, L$)
        ],
      )
    })
  ]
]
== Задача и проблема: ошибка диполя в ближней зоне



#grid(
  columns: (48%, 50%),
  gutter: 16pt,
  [
    #visual-frame(
      cetz.canvas(length: 0.9cm, {
        import cetz.draw: *

        // Катушка X (горизонтальная)
        rect((-2.2, -0.5), (2.2, 0.5), stroke: 1.8pt + col-ml-on, fill: col-ml-on.transparentize(88%), radius: 0.15)
        line((-2.2, 0), (3.0, 0), mark: (end: ">"), stroke: 1.2pt + col-ml-on)
        content((2.95, 0.42), text(size: 11pt, fill: col-ml-on, weight: "bold")[$B_x$])

        // Катушка Y (вертикальная)
        rect((-0.5, -2.2), (0.5, 2.2), stroke: 1.8pt + col-oracle, fill: col-oracle.transparentize(88%), radius: 0.15)
        line((0, -2.2), (0, 2.7), mark: (end: ">"), stroke: 1.2pt + col-oracle)
        content((0.45, 2.55), text(size: 11pt, fill: col-oracle, weight: "bold")[$B_y$])

        // Размеры L и R (вынесены без пересечения со стрелками полей)
        line((-2.2, -0.9), (2.2, -0.9), mark: (start: ">", end: ">"), stroke: 0.9pt + col-muted)
        content((1.4, -1.25), text(size: 10.5pt, fill: col-muted)[длина $L$])

        line((-2.55, -0.5), (-2.55, 0.5), mark: (start: ">", end: ">"), stroke: 0.9pt + col-muted)
        content((-2.75, 0), text(size: 10.5pt, fill: col-muted)[радиус $R$], anchor: "east")

        // Датчик в точке r
        circle((3.25, 2.1), radius: 0.14, fill: col-dipole, stroke: none)
        line((0, 0), (3.12, 2.02), stroke: (paint: col-true, dash: "dashed", thickness: 1.1pt), mark: (end: ">"))
        content((3.25, 2.5), text(size: 11pt, weight: "bold", fill: col-dipole)[Датчик $r$])
      }),
      note: [Маяк: две ортогональные катушки с переменным током],
    )
    #v(8pt)
    - Датчик измеряет поле $arrow(B)$ и оценивает $arrow(r)$
    - Вдали поле дипольное — задача решается аналитически
    - Вблизи геометрия катушек (длина $L$, радиус $R$) искажает поле
    #v(8pt)
    #stack(dir: ltr,
            [
                $
                    arrow(B) (arrow(r)) = mat(
                        a_x cos(omega t) + b_x sin(omega t);
                        a_y cos(omega t) + b_y sin(omega t);
                        a_z cos(omega t) + b_z sin(omega t)
                    ),
                $
            ],
            [
                $
                    dot(B)_x = mat(a_x, b_x), \
                    dot(B)_y = mat(a_y, b_y), \
                    dot(B)_z = mat(a_z, b_z), \
                $
            ]
        )
  ],
  [
    #visual-frame(
      p_s02.render-plot(width: 100%, height: 6.4cm),
    )
    #v(8pt)

    #multipole-diagram()
  ],
)
