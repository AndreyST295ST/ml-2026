#import "../theme.typ": *
#import "../plots/s06_uncertainty_by_mode.typ" as p_s06

== Уверенность модели и многоуровневый откат к диполю

#grid(
  columns: (48%, 50%),
  gutter: 12pt,
  // Левая колонка: нативная CeTZ-схема 3-уровневого контура безопасности
  [
    #align(center)[
      #cetz.canvas(length: 0.84cm, {
        import cetz.draw: *

        // Вход: выход калибратора
        rect((0.6, 10.35), (11.6, 11.65), fill: rgb("#EFF6FF"), stroke: 1.5pt + col-ml-on, radius: 0.18)
        content((6.1, 11.24), text(size: 9.4pt, weight: "bold", fill: col-navy)[Выход калибратора: $(mu_(p_1), hat(sigma)_1^2), (mu_(Delta p_2), hat(sigma)_2^2)$])
        content((6.1, 10.70), text(size: 8.2pt, fill: col-muted)[и априорная дисперсия $sigma_0^2 = EE[y^2]$ из чекпоинта])

        line((6.1, 10.35), (6.1, 9.75), mark: (end: ">"), stroke: 1.4pt + col-muted)

        // Уровень 1: Мягкое смешивание
        rect((0.2, 7.40), (12.0, 9.75), fill: col-warn-bg, stroke: 1.5pt + col-warn-fg, radius: 0.18)
        content((6.1, 9.36), text(size: 9.4pt, weight: "bold", fill: col-warn-fg)[Уровень 1: мягкое смешивание по дисперсии $hat(sigma)_k^2$])
        content((6.1, 8.52), text(size: 9.8pt, fill: col-true)[
          $ w_k = "clip"((sigma_(0,k)^2 - hat(sigma)_k^2) / (sigma_(0,k)^2 + hat(sigma)_k^2), 0, 1), quad p_(k,"эфф") = w_k dot mu_k $
        ])
        content((6.1, 7.72), text(size: 8.2pt, fill: col-muted)[при высокой $hat(sigma)_k^2 >= sigma_(0,k)^2 => w_k = 0$ (плавный уход к диполю)])

        line((6.1, 7.40), (6.1, 6.80), mark: (end: ">"), stroke: 1.4pt + col-muted)
        content((7.15, 7.10), text(size: 8.2pt, fill: col-muted)[$p_"эфф"$])

        // Уровень 2: Физический конус
        rect((0.2, 5.25), (12.0, 6.80), fill: rgb("#DBEAFE"), stroke: 1.5pt + col-ml-on, radius: 0.18)
        content((6.1, 6.38), text(size: 9.4pt, weight: "bold", fill: col-navy)[Уровень 2: физический конус])
        content((6.1, 5.68), text(size: 8.5pt, fill: col-true)[$(p_(1,"эфф"), Delta p_(2,"эфф")) -> (u, v): u >= 0, v >= 0, bar(s) <= 0.95 => (R^*, L^*)$])

        line((6.1, 5.25), (6.1, 4.70), mark: (end: ">"), stroke: 1.4pt + col-muted)

        // Компактный нейтральный узел ЛМ-декодера
        rect((1.8, 3.90), (10.4, 4.70), fill: rgb("#F1F5F9"), stroke: 1.2pt + col-ekf, radius: 0.15)
        content((6.1, 4.30), text(size: 8.8pt, fill: col-muted)[*ЛМ-декодер* по $(R^*, L^*) ->$ кандидат $r^*$])

        line((6.1, 3.90), (6.1, 3.42), mark: (end: ">"), stroke: 1.4pt + col-muted)

        // Уровень 3: Ромб проверки невязки поля (расширенный, текст с запасом)
        line(
          (6.1, 3.42), (10.3, 2.48), (6.1, 1.54), (1.9, 2.48),
          close: true,
          fill: rgb("#FFF7ED"),
          stroke: 1.5pt + col-dipole,
        )
        content((6.1, 2.70), text(size: 8.8pt, weight: "bold", fill: col-navy)[Уровень 3: невязка поля])
        content((6.1, 2.24), text(size: 8.8pt, fill: col-true)[лучше диполя?])

        // Ветка «да» -> Принять расчёт
        line((1.9, 2.48), (1.5, 2.48), (1.5, 1.25), mark: (end: ">"), stroke: 1.5pt + col-oracle)
        content((1.10, 1.95), text(size: 8.6pt, weight: "bold", fill: col-oracle)[да])

        rect((0.2, 0.05), (5.4, 1.25), fill: rgb("#ECFDF5"), stroke: 1.5pt + col-oracle, radius: 0.16)
        content((2.8, 0.86), text(size: 9.2pt, weight: "bold", fill: col-oracle)[Принять $r^*$])
        content((2.8, 0.36), text(size: 8.2pt, fill: col-true)[по катушкам $(R^*, L^*)$])

        // Ветка «нет» -> Жёсткий откат к диполю
        line((10.3, 2.48), (10.7, 2.48), (10.7, 1.25), mark: (end: ">"), stroke: 1.5pt + col-dipole)
        content((11.15, 1.95), text(size: 8.6pt, weight: "bold", fill: col-dipole)[нет])

        rect((6.8, 0.05), (12.0, 1.25), fill: rgb("#FFF7ED"), stroke: 1.5pt + col-dipole, radius: 0.16)
        content((9.4, 0.86), text(size: 9.2pt, weight: "bold", fill: col-dipole)[Откат к диполю])
        content((9.4, 0.36), text(size: 8.2pt, fill: col-true)[жёстко $(R = 0, L = 0)$])
      })
    ]
  ],
  // Правая колонка: график доверия + формула уверенности + KPI
  [
    #align(center)[
      #p_s06.render-plot(width: 100%, height: 4.9cm)
      #v(-4pt)
      #text(size: 10.5pt, fill: col-muted)[Веса доверия $w_1$ (октуполь), $w_2$ (5-й порядок) и общая уверенность $bar(w)$]
    ]
    #v(4pt)
    #box(
      width: 100%,
      fill: col-bg-soft,
      stroke: (left: 3.5pt + col-ml-off, rest: 0.7pt + col-border),
      radius: 4pt,
      inset: (x: 8pt, y: 5pt),
      [
        #set text(size: 10.4pt, fill: col-true)
        #set par(leading: 0.45em)
        *Общая уверенность:* $bar(w) = (w_1 + w_2) / 2 in [0, 1]$ (растёт при снижении $hat(sigma)_k^2$ ниже $sigma_(0,k)^2$).
        Октуполь $p_1$ стабилен ($w_1 > 0.9$), а вес $Delta p_2$ автоматически снижается на коротких траекториях.
      ],
    )
    #v(5pt)
    #grid(
      columns: (1fr, 1fr, 1fr),
      gutter: 6pt,
      kpi-box("2.68 мс", "весь шаг (374 Гц)", accent: col-ml-on),
      kpi-box("0.65 мс", "инференс сети", accent: col-ml-off),
      kpi-box("100%", "сходимость ЛМ", accent: col-oracle),
    )
  ],
)

// Нижняя полоса: краткая сводка обозначений (3 колонки, 11 pt)
#v(1fr)
#box(
  width: 100%,
  fill: col-bg-soft,
  stroke: 0.7pt + col-border,
  radius: 4pt,
  inset: (x: 9pt, y: 4pt),
  grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 10pt,
    [
      #set text(size: 11pt, fill: col-muted)
      #set par(leading: 0.42em)
      $hat(sigma)_1^2, hat(sigma)_2^2$ — дисперсии оценки сети \
      $sigma_(0,k)^2$ — априорная дисперсия выборки
    ],
    [
      #set text(size: 11pt, fill: col-muted)
      #set par(leading: 0.42em)
      $w_1, w_2$ — веса доверия к $p_1, Delta p_2$ \
      $bar(w)$ — общая уверенность модели
    ],
    [
      #set text(size: 11pt, fill: col-muted)
      #set par(leading: 0.42em)
      $bar(s)$ — локальный предел геометрии \
      $(R^*, L^*), r^*$ — оценки маяка и позиции
    ],
  ),
)
