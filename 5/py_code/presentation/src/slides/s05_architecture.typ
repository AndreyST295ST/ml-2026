
#import "../theme.typ": *

== Архитектура и обучение калибратора (DeepSets + внимание)

// ========================================================================= //
// 1. Верхняя часть: схема архитектуры нейросети (CeTZ)
// ========================================================================= //
#align(center)[
  #cetz.canvas(length: 0.85cm, {
    import cetz.draw: *

    // --- Блок 0: Вход (21 безразмерный признак) ---
    rect((0.0, 0.0), (5.5, 5.4), fill: rgb("#EFF6FF"), stroke: 1.5pt + col-ml-on, radius: 0.18)
    content((2.75, 5.05), text(size: 9.5pt, weight: "bold", fill: col-navy)[Вход: $T$ кадров])
    content((2.75, 4.62), text(size: 8.4pt, weight: "bold", fill: col-ml-on)[21 безразм. признак / кадр])
    line((0.25, 4.35), (5.25, 4.35), stroke: 0.6pt + col-border)

    content((0.25, 3.98), anchor: "west", text(size: 7.9pt, fill: col-true)[*6* — нормир. поле $hat(a), hat(b)$])
    content((0.25, 3.48), anchor: "west", text(size: 7.9pt, fill: col-true)[*1* — масштаб $ln(r_"эфф" \/ r_0)$])
    content((0.25, 2.98), anchor: "west", text(size: 7.9pt, fill: col-true)[*3* — инварианты пары $(hat(a), hat(b))$])
    content((0.25, 2.48), anchor: "west", text(size: 7.9pt, fill: col-true)[*5* — дип. решатель (флаг, $hat(r)_"дип"$, $ln$)])
    content((0.25, 1.98), anchor: "west", text(size: 7.9pt, fill: col-true)[*6* — невязка диполя $vec(e)_"дип"$])

    rect((0.22, 0.18), (5.28, 1.55), fill: white, stroke: 0.7pt + col-border, radius: 0.12)
    content((2.75, 1.16), text(size: 7.7pt, weight: "bold", fill: col-navy)[Без утечек $R, L$ · z-норм.])
    content((2.75, 0.58), text(size: 7.5pt, fill: col-muted)[$r_0$ — медиана $r_"эфф"$ (16 кадр.)])

    // Стрелка 0 -> 1
    line((5.5, 2.7), (6.3, 2.7), mark: (end: ">"), stroke: 1.4pt + col-muted)
    content((5.9, 3.04), text(size: 7.6pt, fill: col-muted)[$(T, 21)$])

    // --- Блок 1: Покадровый энкодер phi (стопка кадров) ---
    rect((6.56, 1.06), (10.36, 4.86), fill: rgb("#EFF6FF"), stroke: 0.8pt + col-border, radius: 0.18)
    rect((6.43, 0.93), (10.23, 4.73), fill: rgb("#E0EEFF"), stroke: 1.0pt + col-border, radius: 0.18)
    rect((6.30, 0.80), (10.10, 4.60), fill: rgb("#DBEAFE"), stroke: 1.5pt + col-ml-on, radius: 0.18)

    content((8.20, 4.14), text(size: 9.5pt, weight: "bold", fill: col-navy)[Энкодер кадра $phi$])
    content((8.20, 3.54), text(size: 8.6pt, weight: "bold", fill: col-true)[$21 -> 64 -> 64$])
    content((8.20, 2.98), text(size: 8.0pt, fill: col-muted)[LayerNorm + GELU])
    line((6.55, 2.58), (9.85, 2.58), stroke: 0.6pt + col-border)
    content((8.20, 2.04), text(size: 7.8pt, fill: col-true)[Общие веса для всех $t$])
    content((8.20, 1.38), text(size: 7.6pt, fill: col-muted)[кадр $x_t -> h_t in RR^64$])

    // Разветвление 1 -> 2
    line((10.10, 2.7), (10.68, 2.7), stroke: 1.4pt + col-muted)
    content((10.48, 3.04), text(size: 7.6pt, fill: col-muted)[$h_t$])
    line((10.68, 2.7), (10.68, 3.88), (11.20, 3.88), mark: (end: ">"), stroke: 1.4pt + col-ml-off)
    line((10.68, 2.7), (10.68, 1.24), (11.20, 1.24), mark: (end: ">"), stroke: 1.4pt + col-ml-off)

    // --- Блок 2: Агрегация (инвариантна к порядку) ---
    rect(
      (10.92, 0.0), (18.62, 5.4),
      fill: rgb("#F0FDFA"),
      stroke: (paint: col-ml-off, thickness: 1.2pt, dash: "dashed"),
      radius: 0.2,
    )
    content((14.77, 5.10), text(size: 8.4pt, weight: "bold", fill: col-ml-off)[Агрегация (инвариантна к порядку)])

    // Верхняя ветвь: Взвешенное среднее (внимание)
    rect((11.20, 2.92), (16.52, 4.82), fill: white, stroke: 1.4pt + col-ml-off, radius: 0.15)
    content((13.86, 4.46), text(size: 8.8pt, weight: "bold", fill: col-navy)[Взвеш. среднее (внимание)])
    content((13.86, 3.88), text(size: 7.9pt, fill: col-true)[$64 -> 32 -> 1$ (GELU), softmax])
    content((13.86, 3.28), text(size: 7.8pt, fill: col-muted)[$h_"вним" = sum_t alpha_t h_t$ · фокус на ближних])

    // Нижняя ветвь: Покомпонентный максимум
    rect((11.20, 0.28), (16.52, 2.18), fill: white, stroke: 1.4pt + col-ml-off, radius: 0.15)
    content((13.86, 1.82), text(size: 8.8pt, weight: "bold", fill: col-navy)[Покомпонентный максимум])
    content((13.86, 1.24), text(size: 8.1pt, fill: col-true)[$(h_"макс")_j = max_t (h_t)_j$])
    content((13.86, 0.64), text(size: 7.8pt, fill: col-muted)[ловит редкие ближние кадры])

    // Стрелки в Сборку
    line((16.52, 3.88), (17.02, 3.88), (17.02, 3.38), mark: (end: ">"), stroke: 1.3pt + col-ml-off)
    line((16.52, 1.24), (17.02, 1.24), (17.02, 2.02), mark: (end: ">"), stroke: 1.3pt + col-ml-off)

    // Блок Сборка
    rect((16.82, 2.02), (18.40, 3.38), fill: rgb("#ECFEFF"), stroke: 1.4pt + col-ml-off, radius: 0.15)
    content((17.61, 2.94), text(size: 8.6pt, weight: "bold", fill: col-navy)[Сборка])
    content((17.61, 2.42), text(size: 7.9pt, fill: col-true)[$64 + 64$])

    // Стрелка 2 -> 3
    line((18.62, 2.7), (19.35, 2.7), mark: (end: ">"), stroke: 1.4pt + col-muted)
    content((18.98, 3.04), text(size: 7.6pt, fill: col-muted)[$128$])

    // --- Блок 3: Голова оценки rho ---
    rect((19.35, 0.80), (22.30, 4.60), fill: rgb("#DBEAFE"), stroke: 1.5pt + col-ml-on, radius: 0.18)
    content((20.825, 4.14), text(size: 9.5pt, weight: "bold", fill: col-navy)[Голова $rho$])
    content((20.825, 3.54), text(size: 8.6pt, weight: "bold", fill: col-true)[$128 -> 64 -> 4$])
    content((20.825, 2.98), text(size: 7.8pt, fill: col-muted)[GELU + Softplus])
    content((20.825, 2.50), text(size: 7.6pt, fill: col-muted)[($Delta p_2 >= 0$)])
    line((19.60, 2.12), (22.05, 2.12), stroke: 0.6pt + col-border)
    content((20.825, 1.48), text(size: 7.8pt, weight: "bold", fill: col-ml-on)[~15 тыс. парам.])

    // Стрелка 3 -> 4
    line((22.30, 2.7), (23.00, 2.7), mark: (end: ">"), stroke: 1.4pt + col-muted)

    // --- Блок 4: Выход (4 числа) ---
    rect((23.00, 0.0), (27.55, 5.4), fill: rgb("#ECFDF5"), stroke: 1.5pt + col-oracle, radius: 0.18)
    content((25.275, 5.05), text(size: 9.5pt, weight: "bold", fill: col-navy)[Выход: 4 числа])
    content((25.275, 4.62), text(size: 7.8pt, fill: col-muted)[параметры + дисперсии])

    // Подкарточка p1
    rect((23.22, 2.48), (27.33, 4.35), fill: white, stroke: 1.0pt + col-oracle, radius: 0.14)
    content((25.275, 3.98), text(size: 8.4pt, weight: "bold", fill: col-oracle)[Октуполь ($p_1$)])
    content((25.275, 3.40), text(size: 9.0pt, fill: col-true)[$mu_(p_1), quad hat(sigma)_1^2$])
    content((25.275, 2.82), text(size: 7.5pt, fill: col-muted)[$p_1 = v - 3u$ (издали)])

    // Подкарточка dp2
    rect((23.22, 0.22), (27.33, 2.18), fill: white, stroke: 1.0pt + col-oracle, radius: 0.14)
    content((25.275, 1.80), text(size: 8.4pt, weight: "bold", fill: col-oracle)[5-й порядок ($Delta p_2$)])
    content((25.275, 1.22), text(size: 9.0pt, fill: col-true)[$mu_(Delta p_2), quad hat(sigma)_2^2$])
    content((25.275, 0.62), text(size: 7.5pt, fill: col-muted)[разделяет $R, L$ вблизи])
  })
]

#v(4pt)

// ========================================================================= //
// 2. Средняя часть: (слева) 5 режимов траекторий, (справа) NLL и обучение
// ========================================================================= //
#grid(
  columns: (48%, 50%),
  gutter: 12pt,
  // Левая карточка: CeTZ-визуализация 5 режимов траекторий
  box(
    width: 100%,
    fill: col-bg-soft,
    stroke: (left: 4pt + col-ml-on, rest: 0.7pt + col-border),
    radius: 4pt,
    inset: (x: 8pt, y: 5pt),
    [
      #text(size: 11pt, weight: "bold", fill: col-navy)[Обучающие траектории: 5 режимов (80 маяков × 20 траекторий)]
      #v(2pt)
      #align(center)[
        #cetz.canvas(length: 0.80cm, {
          import cetz.draw: *

          // --- Левая часть: 2D-карта зон вокруг маяка (1-й октант) ---
          let ox = 0.45
          let oy = 0.45
          let r-near = 2.05
          let r-far = 3.85

          merge-path(fill: rgb("#F1F5F9"), stroke: none, {
            line((ox, oy), (ox + r-far, oy))
            arc((ox + r-far, oy), start: 0deg, stop: 90deg, radius: r-far)
            line((ox, oy + r-far), (ox, oy))
          })
          merge-path(fill: rgb("#DBEAFE"), stroke: none, {
            line((ox, oy), (ox + r-near, oy))
            arc((ox + r-near, oy), start: 0deg, stop: 90deg, radius: r-near)
            line((ox, oy + r-near), (ox, oy))
          })

          arc((ox + r-near, oy), start: 0deg, stop: 90deg, radius: r-near, stroke: (paint: col-ml-on, thickness: 0.8pt, dash: "dotted"))
          arc((ox + r-far, oy), start: 0deg, stop: 90deg, radius: r-far, stroke: (paint: col-ekf, thickness: 0.8pt, dash: "dotted"))

          // Оси
          line((ox, oy), (ox + r-far + 0.40, oy), mark: (end: ">"), stroke: 0.9pt + col-muted)
          line((ox, oy), (ox, oy + r-far + 0.35), mark: (end: ">"), stroke: 0.9pt + col-muted)
          content((ox + r-far + 0.32, oy + 0.25), text(size: 7.5pt, fill: col-muted)[$r_perp$])
          content((ox - 0.25, oy + r-far + 0.25), text(size: 7.5pt, fill: col-muted)[$Z$])

          // Подписи зон
          content((ox + r-near, oy - 0.26), text(size: 7.0pt, fill: col-ml-on)[$rho=5$])
          content((ox + r-far - 0.10, oy - 0.26), text(size: 7.0pt, fill: col-ekf)[$rho=15$])

          // 5 стилизованных траекторий
          bezier((ox + 0.65, oy + 0.55), (ox + 1.85, oy + 1.35), (ox + 1.55, oy + 0.25), (ox + 0.90, oy + 1.75), stroke: 1.7pt + col-ml-on)
          line((ox + 0.85, oy + 2.35), (ox + 2.55, oy + 0.65), stroke: 1.6pt + col-ml-off)
          line((ox + 1.25, oy + 0.72), (ox + 1.75, oy + 0.95), stroke: 2.1pt + col-oracle)
          bezier((ox + 1.85, oy + 2.85), (ox + 3.45, oy + 1.55), (ox + 2.75, oy + 3.05), (ox + 3.35, oy + 2.35), stroke: (paint: col-ekf, thickness: 1.6pt, dash: "dashed"))
          line((ox + 0.22, oy + 0.95), (ox + 0.34, oy + 3.15), stroke: (paint: col-dipole, thickness: 1.7pt, dash: "densely-dash-dotted"))

          circle((ox, oy), radius: 0.13, fill: col-navy, stroke: 0.8pt + white)
          content((ox + 0.32, oy - 0.26), text(size: 7.2pt, weight: "bold", fill: col-navy)[маяк])

          // --- Правая часть: бары длин T (кадры) и долей ---
          let bx0 = 8.55
          let bw = 4.25
          let t-x(t) = bx0 + bw * (t / 128.0)

          content((bx0 + bw / 2, 4.35), text(size: 7.8pt, weight: "bold", fill: col-navy)[Длина $T$ (кадры) и доля])

          for tick in (0, 32, 64, 96, 128) {
            let tx = t-x(tick)
            line((tx, 0.55), (tx, 4.02), stroke: 0.45pt + col-border)
            content((tx, 0.30), text(size: 7.0pt, fill: col-muted)[#tick])
          }

          let draw-bar(y, name, share, tmin, tmax, col, dash-style: none) = {
            let st = if dash-style == none { 1.7pt + col } else { (paint: col, thickness: 1.7pt, dash: dash-style) }
            line((5.10, y), (5.58, y), stroke: st)
            content((5.68, y), anchor: "west", text(size: 7.6pt, fill: col-true)[#name #text(fill: col-muted)[(#share)]])
            rect((bx0, y - 0.16), (bx0 + bw, y + 0.16), fill: rgb("#E2E8F0"), stroke: none, radius: 0.06)
            rect((t-x(tmin), y - 0.16), (t-x(tmax), y + 0.16), fill: col, stroke: none, radius: 0.06)
            let label-x = if tmax > 100 { t-x(tmin) - 0.10 } else { t-x(tmax) + 0.10 }
            let label-anc = if tmax > 100 { "east" } else { "west" }
            content((label-x, y), anchor: label-anc, text(size: 7.2pt, weight: "bold", fill: col-navy)[#tmin–#tmax])
          }

          draw-bar(3.65, "Богатая", "35%", 32, 128, col-ml-on)
          draw-bar(2.96, "Прямая", "25%", 24, 96, col-ml-off)
          draw-bar(2.27, "Короткая", "15%", 8, 24, col-oracle)
          draw-bar(1.58, "Дальняя", "15%", 16, 64, col-ekf, dash-style: "dashed")
          draw-bar(0.89, "Около оси", "10%", 16, 64, col-dipole, dash-style: "densely-dash-dotted")
        })
      ]
    ],
  ),
  // Правая колонка: Функция потерь + Стадии обучения и тест
  [
    #box(
      width: 100%,
      fill: col-bg-soft,
      stroke: (left: 4pt + col-oracle, rest: 0.7pt + col-border),
      radius: 4pt,
      inset: (x: 8pt, y: 5pt),
      [
        #text(size: 11pt, weight: "bold", fill: col-navy)[Гауссова функция потерь (NLL)]
        #h(4pt)
        #text(size: 10pt, fill: col-muted)[(AdamW · 59.2 с на CPU)]
        #v(-4pt)
        #text(size: 11.5pt)[
          $ cal(L) = 1/2 sum_(k in {1, 2}) ( (y_k - mu_k)^2 / hat(sigma)_k^2 + ln hat(sigma)_k^2 ), quad y = (p_1, Delta p_2) $
        ]
        #v(-5pt)
        #text(size: 10pt, fill: col-true)[
          Учит и поправку $mu_k$, и честную дисперсию $hat(sigma)_k^2$: при росте ошибки сети выгоднее поднять $hat(sigma)_k^2$, чем завышать уверенность.
        ]
      ],
    )
    #v(4pt)
    #box(
      width: 100%,
      fill: col-bg-soft,
      stroke: (left: 4pt + col-navy, rest: 0.7pt + col-border),
      radius: 4pt,
      inset: (x: 8pt, y: 5pt),
      [
        #text(size: 11pt, weight: "bold", fill: col-navy)[Поэтапное обучение и проверка ($s in [0.05, 0.50]$ м)]
        #v(1pt)
        #set text(size: 10pt)
        #set par(leading: 0.45em)
        - *Стадия 1 (35 эп.):* богатые траектории, шум $0..0.5$ нТл — учит физику.
        - *Стадия 2 (до 65 эп.):* все 5 режимов, шум $0..5$ нТл, $B_0 plus.minus 1%$, обрезка 35% (онлайн); лучшие веса по валидации.
        - *Разбиение (80 маяков):* обучение/вал. $L\/(2R) in [0.32, 2.34]$ (52/12); тест (вне обучения) — новые маяки и края $[0.25, 0.32] union [2.34, 3.0]$ (16).
      ],
    )
  ],
)

// ========================================================================= //
// 3. Нижняя полоса: краткая сводка обозначений (3 колонки, 11 pt)
// ========================================================================= //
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
      $x_t, h_t$ — признаки и вектор кадра $t$ \
      $vec(e)_"дип"$ — нормир. невязка диполя
    ],
    [
      #set text(size: 11pt, fill: col-muted)
      #set par(leading: 0.42em)
      $r_"эфф"$ — дальность по амплитуде поля \
      $rho = r \/ s$ — дальность в радиусах $s$
    ],
    [
      #set text(size: 11pt, fill: col-muted)
      #set par(leading: 0.42em)
      $u = (R \/ r_0)^2, v = (L \/ r_0)^2$ \
      $p_1, Delta p_2$ — октуполь и 5-й порядок
    ],
  ),
)
