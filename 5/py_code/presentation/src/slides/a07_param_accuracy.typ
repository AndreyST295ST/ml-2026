#import "../theme.typ": *
#import "../plots/a07_param_parity.typ" as p_a07

== A7. Точность оценки параметров (p₁, δp₂)

#grid(
  columns: (48%, 48%),
  gutter: 14pt,
  visual-frame(
    p_a07.render-p1(width: 100%, height: 6.4cm),
    note: [Соответствие оценки p̂₁ истинному октупольному параметру p₁],
  ),
  visual-frame(
    p_a07.render-dp2(width: 100%, height: 6.4cm),
    note: [Соответствие оценки δp̂₂ истинному параметру 5-го порядка δp₂],
  ),
)
