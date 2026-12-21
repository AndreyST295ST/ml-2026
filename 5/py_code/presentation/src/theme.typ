// Единая тема, палитра и компоненты презентации
// Каркас: touying 0.6.1 + university-theme

#import "@preview/touying:0.6.1": *
#import themes.university: *
#import "@preview/cetz:0.4.2"
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

// ========================================================================= //
// Единая палитра (обязательна для всех графиков и схем, §5 ТЗ)
// ========================================================================= //
#let col-true     = rgb("#111827") // Истина — чёрный, сплошная
#let col-dipole   = rgb("#EA580C") // Диполь — красно-оранжевый, сплошная
#let col-ml-on    = rgb("#2563EB") // ML онлайн — синий, сплошная
#let col-ml-off   = rgb("#0891B2") // ML офлайн — бирюзовый, пунктир
#let col-ekf      = rgb("#6B7280") // Фильтр Калмана — серый, штрихпунктир
#let col-oracle   = rgb("#059669") // Оракул — зелёный, пунктир

// Вспомогательные цвета UI
#let col-navy     = rgb("#1E3A5F")
#let col-bg-soft  = rgb("#F8FAFC")
#let col-border   = rgb("#CBD5E1")
#let col-muted    = rgb("#475569")
#let col-warn-bg  = rgb("#FEF3C7")
#let col-warn-fg  = rgb("#92400E")

#let series-color(key) = {
  if key == "true" { col-true }
  else if key == "dipole" or key == "val" or key == "near_axis" { col-dipole }
  else if key == "ml_online" or key == "train" or key == "gate_p1" or key == "near_rich" { col-ml-on }
  else if key == "ml_offline" or key == "ml_online_far" or key == "gate_dp2" or key == "mixed" { col-ml-off }
  else if key == "ekf" or key == "far_only" { col-ekf }
  else if key == "oracle" or key == "conf" { col-oracle }
  else { col-navy }
}

// ========================================================================= //
// Компоненты оформления слайдов
// ========================================================================= //

// KPI-плашка: крупная цифра (40–60 pt) + подпись в одну строку
#let kpi-box(value, label, title: none, accent: col-navy) = {
  box(
    width: 100%,
    fill: col-bg-soft,
    stroke: (left: 4pt + accent, rest: 0.7pt + col-border),
    radius: 4pt,
    inset: (x: 9pt, y: 6pt),
    [
      #if title != none [
        #text(size: 11pt, weight: "bold", fill: col-navy)[#title]
        #v(-0.2em)
      ]
      #text(size: 30pt, weight: "bold", fill: accent)[#value]
      #v(-0.35em)
      #text(size: 11.5pt, fill: col-muted)[#label]
    ]
  )
}

// Видимая заглушка ⟨TBD⟩
#let tbd(what) = {
  box(
    fill: col-warn-bg,
    stroke: 0.8pt + col-warn-fg,
    radius: 3pt,
    inset: (x: 5pt, y: 2pt),
    text(size: 13pt, weight: "bold", fill: col-warn-fg)[⟨TBD: #what⟩]
  )
}

// Обёртка для визуального блока (без заголовка внутри рисунка)
#let visual-frame(body, note: none) = {
  box(
    width: 100%,
    inset: 4pt,
    [
      #align(center)[#body]
      #if note != none {
        v(2pt)
        align(center)[#text(size: 14pt, fill: col-muted)[#note]]
      }
    ]
  )
}

// Узкая полоса ограничений/итогов внизу слайда
#let bottom-strip(..items) = {
  v(1fr)
  box(
    width: 100%,
    fill: col-bg-soft,
    stroke: 0.7pt + col-border,
    radius: 4pt,
    inset: (x: 9pt, y: 5pt),
    grid(
      columns: items.pos().len(),
      gutter: 12pt,
      ..items.pos().map(it => text(size: 11.5pt, fill: col-muted)[• #it])
    )
  )
}

// Отображение SVG-диаграммы (если файл отсутствует, выводим заглушку)
#let diagram-svg(path, width: 100%, fallback-label: "отрендерите .dot -> .svg") = {
  // В Typst нельзя проверить существование файла в runtime без try,
  // поэтому compile.zsh предварительно рендерит .dot -> .svg.
  image(path, width: width)
}

// Инициализация темы презентации (на базе шаблона пользователя, без логотипа)
#let apply-presentation-theme(doc) = {
  show: university-theme.with(
    aspect-ratio: "16-9",
    config-common(zero-margin-header: false),
    config-page(
      margin: (x: 1.6em, top: 3.3em, bottom: 1.9em),
      header-ascent: 0.4em,
      footer-descent: 15%,
      footer: [],
    ),
    config-info(
      title: [Компенсация ошибки навигации по магнитному маяку с помощью машинного обучения],
      subtitle: [],
      author: [Калачёва Айталина, Шептухин Павел],
      date: datetime.today().display("[year].[month].[day]"),
      institution: [СПбПУ Петра Великого],
    ),
    progress-bar: false,
    header-right: none,
    header: self => {
      block(width: 100%, inset: (top: 0.55em, bottom: 0.2em), {
        set text(font: "Arial", size: 19pt, weight: "bold", fill: col-navy)
        utils.display-current-heading(level: 2)
      })
    },
    footer-columns: (36%, 36%, 28%),
    footer-a: self => pad(left: 0.8em, text(size: 9pt)[#self.info.author]),
    footer-b: self => text(size: 9pt)[#self.info.institution],
    footer-c: self => pad(right: 0.8em, {
      set text(size: 9pt)
      h(1fr)
      utils.display-info-date(self)
      h(1.2em)
      context {
        let cur = utils.slide-counter.get().first()
        let secs = query(heading.where(level: 1))
        let tot = if secs.len() >= 2 {
          utils.slide-counter.at(secs.at(1).location()).first() - 1
        } else {
          utils.last-slide-number
        }
        [#cur / #tot]
      }
    }),
    config-methods(
      init: (self: none, body) => {
        set text(font: "Arial", size: 14.5pt, lang: "ru")
        set par(justify: false, leading: 0.55em)
        body
      },
    ),
  )
  doc
}

// Поддержка встроенного рендера Graphviz (.dot) через WASM
#import "@preview/diagraph:0.3.3": raw-render

#let diagram-dot(path, width: auto, height: auto) = {
  let resolved = if path.starts-with("../../diagrams/") {
    "../diagrams/" + path.trim("../../diagrams/", at: start)
  } else {
    path
  }
  align(center)[
    #raw-render(raw(read(resolved)), width: width, height: height)
  ]
}
