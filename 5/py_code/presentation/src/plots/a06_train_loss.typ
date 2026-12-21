#import "_common.typ": *
#let render-plot(width: 100%, height: 8.5cm) = plot-from-json("../../data/a06_train_loss_curves.json", width: width, height: height, xlabel-override: "Эпоха", ylabel-override: "Функция потерь")
