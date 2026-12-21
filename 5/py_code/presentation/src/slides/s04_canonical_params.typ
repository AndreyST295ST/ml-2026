#import "../theme.typ": *
#import "../plots/s04_canon_coords_figures.typ" : *

== Ключевая идея: канонические координаты (u, v)

#grid(
  columns: (48%, 48%),
  gutter: 16pt,
  // Левая панель: нелинейное пространство (R, L)
  octupole-rl-plot(
      w: 7.4,
      h: 4.5,
      ax: 0.1,
      bx: 4.0,
      f: x => calc.sqrt(4 + 3 * x * x),
      pad: 0.06,
      tick-mode: "values", // "values" (числа) или "symbols" (R_A, R_M, R_B)
      show-projections: true,
      curve-label-t: 0.5, // положение подписи вдоль кривой (0..1)
  ),
  // Правая панель: линейное пространство (u, v)
  octupole-uv-plot(
    w: 7.4,
    h: 4.5,
    ax: 0.1,
    bx: 4.0,
    f: x => calc.sqrt(4 + 3 * x * x),
    r0: 1.0,
    pad: 0.06,
    tick-mode: "values",
    show-projections: true,
    line-label: [прямая $v - 3u = p_1$],
  )
)

#v(6pt)
#grid(
  columns: (38%, 60%),
  gutter: 14pt,
  box(
    width: 100%,
    fill: col-bg-soft,
    stroke: (left: 4pt + col-navy, rest: 0.7pt + col-border),
    radius: 4pt,
    inset: 8pt,
    [
      $ u = (R / r_0)^2 >= 0, quad v = (L / r_0)^2 >= 0 $
      $ p_1 = v - 3 u quad ("ведущий октуполь") $
    ],
  ),
  [
    - *Одинаковое поле* соответствует кривой в $(R, L)$, но *прямой* в $(u, v)$
    - Усреднение оценок по кадрам в $(u, v)$ не искажает октупольный момент
    - Условие $u >= 0, v >= 0$ исключает физически невозможные катушки
  ],
)
