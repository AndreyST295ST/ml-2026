#import "_common.typ": *
// Точные данные из reports/gate0/gate0_report.md (l=5, 2 итерации против диполя)
#let render-plot(width: 100%, height: 6.8cm) = {
  let zones = (0, 1, 2, 3, 4)
  let labels = ("[1.1,1.5)", "[1.5,2)", "[2,3)", "[3,5)", "[5,15]")
  let dip-p95 = (345.4, 292.5, 268.8, 236.6, 164.2)
  let l5-p95  = (268.4, 259.1, 185.0,  88.0,   7.4)
  responsive-diagram(
    width: width,
    height: height,
    xlabel: [Зона дальности ρ = r / s],
    ylabel: [Ошибка p95 позиции (мм)],
    xaxis: (ticks: labels.enumerate().map(((i, c)) => (i, text(size: 8.5pt)[#c]))),
    legend: (position: top + right),
    lq.plot(zones, dip-p95, mark: "o", stroke: series-stroke("dipole"), label: "Диполь"),
    lq.plot(zones, l5-p95, mark: "s", stroke: series-stroke("ekf"), label: "Мультиполь l=5 (2 ит.)"),
  )
}
