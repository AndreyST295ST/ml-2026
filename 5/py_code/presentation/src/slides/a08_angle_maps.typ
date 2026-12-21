#import "../theme.typ": *
#import "../plots/a08_err_vs_z_angle.typ" as p_a08

== A8. Угловая зависимость и 3D-проекция

#grid(
  columns: (48%, 48%),
  gutter: 14pt,
  visual-frame(
    p_a08.render-plot(width: 100%, height: 6.8cm),
    note: [Ошибка позиции в зависимости от полярного угла датчика θ],
  ),
  visual-frame(
    image("../../images/a08_traj_3d_alt.svg", height: 7.0cm),
    note: [Альтернативная 3D-проекция траектории в ближней зоне],
  ),
)
