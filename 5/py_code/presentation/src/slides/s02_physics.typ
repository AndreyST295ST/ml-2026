/*
#import "../theme.typ": *
#import "../plots/s02_dipole_near_zone.typ" as p_s02

== Проблема: ошибка диполя в ближней зоне

#grid(
  columns: (48%, 50%),
  gutter: 14pt,
  visual-frame(
    image("../../images/s01_traj_3d.svg", height: 8.6cm),
    note: [Траектория датчика: истина, дипольная оценка и ML-калибратор],
  ),
  [
    #visual-frame(
      p_s02.render-plot(width: 100%, height: 6.4cm),
      note: [Ошибка дипольной модели: медиана (p50) и 95-й перцентиль (p95)],
    )
    #v(4pt)
    #box(
      width: 100%,
      fill: col-bg-soft,
      stroke: (left: 4pt + col-dipole, rest: 0.7pt + col-border),
      radius: 4pt,
      inset: (x: 9pt, y: 6pt),
      text(size: 14pt)[
        *Навигация чисто по диполю* на дистанции \[1.05, 1.5): p95 достигает *526 мм*, в *64.8%* ближних точек решатель не сходится.
      ],
    )
  ],
)
*/
