#!/usr/bin/env zsh
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
PROJECT_ROOT="${SCRIPT_DIR:h}"

cd "$SCRIPT_DIR"

# 1. Подготовка данных и 3D SVG (если есть исходники; без torch/mag_nav)
if command -v python3 >/dev/null 2>&1; then
  python3 "$PROJECT_ROOT/scripts/prepare_presentation_data.py"
  python3 "$PROJECT_ROOT/scripts/render_presentation_3d.py"
fi

# 2. Рендер Graphviz .dot -> .svg (если установлен dot)
if command -v dot >/dev/null 2>&1; then
  for dotfile in "$SCRIPT_DIR"/diagrams/*.dot(.N); do
    svgfile="${dotfile:r}.svg"
    dot -Tsvg "$dotfile" -o "$svgfile"
  done
else
  echo "[warn] Graphviz (dot) не найден — пропуск рендеринга .dot -> .svg" >&2
fi

# 3. Сборка PDF через Typst
mkdir -p "$SCRIPT_DIR/out"
typst compile --root "$PROJECT_ROOT" "$SCRIPT_DIR/src/main.typ" "$SCRIPT_DIR/out/out.pdf"
echo "Сборка завершена: $SCRIPT_DIR/out/out.pdf"
