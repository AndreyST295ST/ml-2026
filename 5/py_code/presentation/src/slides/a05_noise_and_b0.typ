#import "../theme.typ": *
#import "../plots/a05_noise_b0.typ" as p_a05

== A5. Устойчивость к шуму и ошибке B₀

#grid(
  columns: (48%, 48%),
  gutter: 14pt,
  visual-frame(
    p_a05.render-noise(width: 100%, height: 6.2cm),
    note: [Ошибка позиции при росте шума σ (нТл)],
  ),
  visual-frame(
    p_a05.render-b0(width: 100%, height: 6.2cm),
    note: [Влияние ошибки паспортного момента B₀ (±1%)],
  ),
)
