#import "../theme.typ": *
#import "../plots/a06_train_loss.typ" as p_a06

== A6. Пайплайн обучения и сходимость

#grid(
  columns: (44%, 54%),
  gutter: 14pt,
  visual-frame(
    diagram-dot("../../diagrams/pipeline.dot", height: 8.6cm),
    note: [Генерация маяков Соболя, обучение DeepSets + Attention с NLL],
  ),
  [
    #visual-frame(
      p_a06.render-plot(width: 100%, height: 6.2cm),
      note: [Сходимость гауссовой функции потерь (NLL) при обучении],
    )
    #v(6pt)
    - Время обучения на CPU: *59.2 с* (по маякам: 33.5 с, экстраполяция: 25.7 с)
    - Тестовые выборки: 240 траекторий (новые маяки) и 320 (экстраполяция)
  ],
)
