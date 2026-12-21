"""Статический чекер чистоты клиентских сценариев usage/ по SPEC.md.

Проверяет один или несколько файлов ``target.usage_file`` на соответствие границам
конкретного ``workflow/<id>/SPEC.md`` сразу после прохода ``ergonomist:write_usage``,
когда целевой модуль ``target.file`` ещё не существует.

Ограничения реализации:
- строго статический анализ (``ast`` + ``tokenize`` + ``sys.stdlib_module_names`` + YAML);
- никакого ``importlib.import_module`` и исполнения проверяемого кода;
- все нарушения за один проход собираются и печатаются в едином формате
  ``[USAGE: Категория]`` / ``Почему нельзя`` / ``Как исправить``.

Коды возврата:
- 0 — нарушений нет;
- 1 — найдено одно или несколько нарушений в ``usage_file``;
- 2 — ошибка входного ``SPEC.md`` (файл не найден, битый YAML, отсутствуют обязательные поля).
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


_IGNORE_COMMENT_RE = re.compile(r"#\s*(?:type|pyright)\s*:\s*ignore\b", re.IGNORECASE)
_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_FORBIDDEN_TYPING_SYMBOLS = frozenset({"Any", "cast"})


class SpecError(Exception):
    """Ошибка чтения или структуры входного файла SPEC.md (код возврата 2)."""


@dataclass(frozen=True)
class SpecConfig:
    """Извлечённые из YAML-заголовка SPEC.md параметры проверки."""

    spec_path: Path
    target_module: str
    target_file: str | None
    usage_file: str
    allowed_project: tuple[str, ...]
    allowed_external: tuple[str, ...]
    forbidden_public_types: tuple[str, ...]
    checklist_ids: tuple[str, ...]


@dataclass(frozen=True)
class Violation:
    """Одно обнаруженное нарушение чистоты usage_file."""

    category: str
    file_label: str
    line: int
    what: str
    why: str
    how: str

    def format(self) -> str:
        return (
            f"[USAGE: {self.category}] {self.file_label}:{self.line} — {self.what}.\n"
            f"Почему нельзя: {self.why}\n"
            f"Как исправить: {self.how}"
        )


# --- Разбор SPEC.md -----------------------------------------------------------


def _extract_frontmatter(text: str, spec_path: Path) -> str:
    """Извлечь YAML-блок между открывающим и закрывающим ``---``."""
    lines = text.splitlines()
    if not lines or lines[0].lstrip("\ufeff").strip() != "---":
        raise SpecError(f"{spec_path}: отсутствует открывающий разделитель YAML-заголовка '---'.")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() in ("---", "..."):
            end_idx = idx
            break

    if end_idx is None:
        raise SpecError(f"{spec_path}: отсутствует закрывающий разделитель YAML-заголовка '---'.")

    return "\n".join(lines[1:end_idx])


def _require_mapping(parent: dict[str, Any], key: str, spec_path: Path) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise SpecError(f"{spec_path}: обязательный раздел '{key}' отсутствует или не является словарём.")
    return value


def _require_non_empty_str(parent: dict[str, Any], key: str, prefix: str, spec_path: Path) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SpecError(f"{spec_path}: обязательное поле '{prefix}.{key}' должно быть непустой строкой.")
    return value.strip()


def _require_str_list(parent: dict[str, Any], key: str, prefix: str, spec_path: Path) -> tuple[str, ...]:
    if key not in parent:
        raise SpecError(f"{spec_path}: отсутствует обязательное поле '{prefix}.{key}'.")
    value = parent[key]
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise SpecError(
            f"{spec_path}: поле '{prefix}.{key}' должно быть списком непустых строк (или пустым)."
        )
    return tuple(item.strip() for item in value)


def load_spec(spec_path: Path) -> SpecConfig:
    """Прочитать и провалидировать обязательные поля YAML-заголовка SPEC.md."""
    if yaml is None:
        raise SpecError("Не установлен пакет PyYAML (модуль 'yaml'). Установи его: uv add --dev pyyaml")
    if not spec_path.is_file():
        raise SpecError(f"Файл спецификации не найден: {spec_path}")

    try:
        raw_text = spec_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpecError(f"{spec_path}: не удалось прочитать файл: {exc}") from exc

    frontmatter = _extract_frontmatter(raw_text, spec_path)
    try:
        data = yaml.safe_load(frontmatter)
    except yaml.YAMLError as exc:
        raise SpecError(f"{spec_path}: синтаксическая ошибка YAML: {exc}") from exc

    if not isinstance(data, dict):
        raise SpecError(f"{spec_path}: YAML-заголовок должен быть словарём.")

    target = _require_mapping(data, "target", spec_path)
    target_module = _require_non_empty_str(target, "module", "target", spec_path)
    usage_file = _require_non_empty_str(target, "usage_file", "target", spec_path)
    raw_target_file = target.get("file")
    target_file = raw_target_file.strip() if isinstance(raw_target_file, str) and raw_target_file.strip() else None

    dependencies = _require_mapping(data, "dependencies", spec_path)
    allowed_project = _require_str_list(dependencies, "allowed_project", "dependencies", spec_path)
    allowed_external = _require_str_list(dependencies, "allowed_external", "dependencies", spec_path)
    forbidden_public_types = _require_str_list(
        dependencies, "forbidden_public_types", "dependencies", spec_path
    )

    raw_checklist = data.get("checklist")
    if not isinstance(raw_checklist, list) or not raw_checklist:
        raise SpecError(f"{spec_path}: обязательное поле 'checklist' должно быть непустым списком пунктов.")

    checklist_ids: list[str] = []
    for idx, entry in enumerate(raw_checklist, start=1):
        if not isinstance(entry, dict):
            raise SpecError(f"{spec_path}: элемент checklist[{idx}] должен быть словарём с полем 'id'.")
        item_id = entry.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise SpecError(f"{spec_path}: у элемента checklist[{idx}] отсутствует непустое поле 'id'.")
        checklist_ids.append(item_id.strip())

    return SpecConfig(
        spec_path=spec_path,
        target_module=target_module,
        target_file=target_file,
        usage_file=usage_file,
        allowed_project=allowed_project,
        allowed_external=allowed_external,
        forbidden_public_types=forbidden_public_types,
        checklist_ids=tuple(checklist_ids),
    )


# --- Вспомогательные предикаты -----------------------------------------------


def _module_under(module: str, prefix: str) -> bool:
    """``module`` совпадает с ``prefix`` или лежит внутри него по границам точек."""
    return module == prefix or module.startswith(prefix + ".")


def _has_private_segment(module: str) -> bool:
    """Есть ли в пути модуля сегмент, начинающийся с одиночного или любого ``_``."""
    return any(part.startswith("_") for part in module.split("."))


def _is_dunder(name: str) -> bool:
    """Является ли имя специальным dunder-именем вида ``__name__``."""
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def _is_single_private_attr(name: str) -> bool:
    """Атрибут начинается с ``_``, но не является dunder-именем."""
    return name.startswith("_") and not _is_dunder(name)


def _match_prefix(target: str, prefixes: tuple[str, ...]) -> str | None:
    """Вернуть первый совпавший префикс по границам точек или ``None``."""
    for prefix in prefixes:
        if _module_under(target, prefix):
            return prefix
    return None


def _is_target_package(spec: SpecConfig) -> bool:
    """Признак того, что ``target.module`` объявлен как пакет (``__init__.py``)."""
    if spec.target_file is None:
        return False
    return Path(spec.target_file).name == "__init__.py"


# --- Проверки 6 правил -------------------------------------------------------


def check_usage_file(spec: SpecConfig, root: Path) -> list[Violation]:
    """Прогнать все 6 правил чистоты на ``spec.usage_file`` и вернуть список нарушений."""
    file_label = spec.usage_file
    usage_path = Path(spec.usage_file)
    if not usage_path.is_absolute():
        usage_path = root / usage_path

    # Правило 1 (часть 1): существование, чтение, синтаксис
    if not usage_path.is_file():
        return [
            Violation(
                category="Структура",
                file_label=file_label,
                line=1,
                what="файл сценариев не найден",
                why="без target.usage_file невозможно проверить приёмочные сценарии эргономиста.",
                how=f"создай файл {file_label} на этапе ergonomist:write_usage.",
            )
        ]

    try:
        source = usage_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [
            Violation(
                category="Структура",
                file_label=file_label,
                line=1,
                what=f"файл не читается в UTF-8 ({exc})",
                why="исходник обязан разбираться статически без ошибок кодировки.",
                how=f"сохрани {file_label} в кодировке UTF-8.",
            )
        ]

    try:
        tree = ast.parse(source, filename=file_label)
    except SyntaxError as exc:
        return [
            Violation(
                category="Структура",
                file_label=file_label,
                line=exc.lineno or 1,
                what=f"синтаксическая ошибка Python ({exc.msg})",
                why="файл с SyntaxError не может быть проверен ни чекером, ни pyright.",
                how="исправь синтаксис Python и повтори прогон.",
            )
        ]

    violations: list[Violation] = []

    # Токены (комментарии нужны для Правил 5 и 6)
    comments: list[tuple[int, str]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                comments.append((tok.start[0], tok.string))
    except tokenize.TokenError as exc:
        violations.append(
            Violation(
                category="Структура",
                file_label=file_label,
                line=exc.args[1][0] if len(exc.args) > 1 and isinstance(exc.args[1], tuple) else 1,
                what=f"ошибка токенизации ({exc.args[0]})",
                why="некорректные токены мешают проверке комментариев и директив.",
                how="исправь незакрытые строки/скобки в файле.",
            )
        )

    # Правило 1 (часть 2): наличие хотя бы одной тестовой функции test_*
    test_names = _collect_test_names(tree)
    if not test_names:
        violations.append(
            Violation(
                category="Структура",
                file_label=file_label,
                line=1,
                what="не найдено ни одной тестовой функции test_*",
                why="target.usage_file обязан содержать исполняемые приёмочные сценарии pytest.",
                how="добавь функции верхнего уровня (или методы тестового класса) с именами test_*.",
            )
        )

    # Правила 2, 3, 4 и часть 5 (AST: импорты, атрибуты, typing.Any/cast)
    _check_imports_and_typing(tree, spec, file_label, violations)
    _check_private_attributes(tree, file_label, violations)

    # Правило 5 (tokenize: # type: ignore и # pyright: ignore)
    for line_no, comment_text in comments:
        if _IGNORE_COMMENT_RE.search(comment_text):
            violations.append(
                Violation(
                    category="Обход типизации",
                    file_label=file_label,
                    line=line_no,
                    what=f"запрещённая директива подавления типизации ({comment_text.strip()})",
                    why="директивы type: ignore / pyright: ignore скрывают несовпадение клиентского вызова и сигнатуры.",
                    how="убери комментарий ignore и согласуй типы через сигнатуру или REQUEST архитектору.",
                )
            )

    # Правило 6: прослеживаемость чеклиста ТЗ (R1..Rn)
    _check_checklist_traceability(tree, test_names, comments, spec, file_label, violations)

    violations.sort(key=lambda v: (v.line, v.category, v.what))
    return violations


def _collect_test_names(tree: ast.Module) -> list[str]:
    """Собрать имена тестовых функций верхнего уровня и методов test_* внутри классов."""
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith(
                    "test_"
                ):
                    names.append(member.name)
    return names


def _check_imports_and_typing(
    tree: ast.Module,
    spec: SpecConfig,
    file_label: str,
    violations: list[Violation],
) -> None:
    """Правила 2, 3 (импорты), 4 (белый список) и 5 (typing.Any / typing.cast)."""
    project_root = spec.target_module.split(".")[0]
    usage_top = Path(spec.usage_file).parts[0] if Path(spec.usage_file).parts else "usage"
    target_is_pkg = _is_target_package(spec)
    allowed_external_roots = frozenset(pkg.split(".")[0] for pkg in spec.allowed_external)

    def is_target_allowed(mod: str) -> bool:
        if mod == spec.target_module:
            return True
        if target_is_pkg and _module_under(mod, spec.target_module):
            return True
        return False

    def is_project_allowed(mod: str) -> bool:
        return any(_module_under(mod, prefix) for prefix in spec.allowed_project)

    def is_allowed_module(mod: str) -> bool:
        head = mod.split(".")[0]
        if head == "__future__" or head in sys.stdlib_module_names:
            return True
        if _module_under(mod, "pytest"):
            return True
        if _module_under(mod, usage_top) or _module_under(mod, "usage"):
            return False
        if is_target_allowed(mod) or is_project_allowed(mod):
            return True
        if _module_under(mod, project_root):
            return False
        if head in allowed_external_roots and _match_prefix(mod, spec.forbidden_public_types) is None:
            return True
        return False

    def is_container_of_allowed(mod: str) -> bool:
        """Пакет-контейнер для target.module или разрешённого проектного листа (``from pkg import leaf``)."""
        candidates = (spec.target_module, *spec.allowed_project)
        return any(prefix != mod and _module_under(prefix, mod) for prefix in candidates)

    typing_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                bound = alias.asname or mod.split(".")[0]
                if mod in _TYPING_MODULES:
                    typing_aliases.add(bound)

                # Правило 2: запрещённые бэкенды
                bad_backend = _match_prefix(mod, spec.forbidden_public_types)
                if bad_backend is not None:
                    violations.append(
                        Violation(
                            category="Запрещённый бэкенд",
                            file_label=file_label,
                            line=node.lineno,
                            what=f"импорт запрещённого бэкенда '{mod}' (префикс '{bad_backend}')",
                            why="клиентский код в usage/ не имеет права зависеть от внутреннего бэкенда из forbidden_public_types.",
                            how="убери импорт бэкенда и выражай входные данные и проверки через публичный словарь границы.",
                        )
                    )
                    continue

                # Правило 3: приватные сегменты внутри проекта
                if _module_under(mod, project_root) and _has_private_segment(mod):
                    violations.append(
                        Violation(
                            category="Приватный доступ",
                            file_label=file_label,
                            line=node.lineno,
                            what=f"импорт приватного модуля '{mod}'",
                            why="клиентский код обязан работать только через публичную поверхность (__all__), не заглядывая за фасад.",
                            how=f"импортируй публичные имена из '{spec.target_module}' или разрешённых модулей SPEC.md.",
                        )
                    )
                    continue

                # Правило 4: запрет usage.* и белый список импортов
                if _module_under(mod, "usage") or _module_under(mod, usage_top):
                    violations.append(
                        Violation(
                            category="Запрещённый импорт",
                            file_label=file_label,
                            line=node.lineno,
                            what=f"импорт из директории сценариев '{mod}'",
                            why="в usage/ запрещена собственная библиотека хелперов — обёртки скрывают реальный boilerplate клиента.",
                            how="убери вспомогательный модуль и пиши прямой клиентский Python-код в самом файле сценариев.",
                        )
                    )
                    continue

                if not is_allowed_module(mod):
                    violations.append(
                        Violation(
                            category="Запрещённый импорт",
                            file_label=file_label,
                            line=node.lineno,
                            what=f"импорт '{mod}' не входит в белый список SPEC.md",
                            why="сценарии usage/ могут использовать только target.module, разрешённые зависимости SPEC.md, stdlib и pytest.",
                            how=(
                                f"убери '{mod}' либо используй только '{spec.target_module}', "
                                f"проектные {spec.allowed_project}, внешние {spec.allowed_external}, stdlib и pytest."
                            ),
                        )
                    )

        elif isinstance(node, ast.ImportFrom):
            # Правило 4: относительные импорты в usage/ всегда запрещены
            if node.level > 0:
                rel_target = f"{'.' * node.level}{node.module or ''}"
                violations.append(
                    Violation(
                        category="Запрещённый импорт",
                        file_label=file_label,
                        line=node.lineno,
                        what=f"относительный импорт 'from {rel_target} import ...'",
                        why="относительные импорты в usage/ позволяют создавать локальные хелперы и скрывать boilerplate клиента.",
                        how="убери относительный импорт и используй прямой клиентский код с абсолютными импортами из белого списка.",
                    )
                )
                continue

            base = node.module or ""

            # Правило 5: from typing import Any / cast
            if base in _TYPING_MODULES:
                for alias in node.names:
                    if alias.name in _FORBIDDEN_TYPING_SYMBOLS:
                        violations.append(
                            Violation(
                                category="Обход типизации",
                                file_label=file_label,
                                line=node.lineno,
                                what=f"запрещён импорт '{base}.{alias.name}'",
                                why="Any и cast маскируют несовпадение типов перед pyright и обесценивают проверку стыковки с сигнатурами.",
                                how=f"убери '{alias.name}' и используй точные публичные типы или оставь вывод типа pyright.",
                            )
                        )

            # Правило 2: запрещённый бэкенд в базе или конкретном имени
            bad_base = _match_prefix(base, spec.forbidden_public_types)
            if bad_base is not None:
                violations.append(
                    Violation(
                        category="Запрещённый бэкенд",
                        file_label=file_label,
                        line=node.lineno,
                        what=f"импорт из запрещённого бэкенда '{base}' (префикс '{bad_base}')",
                        why="клиентский код в usage/ не имеет права зависеть от внутреннего бэкенда из forbidden_public_types.",
                        how="убери импорт бэкенда и выражай входные данные и проверки через публичный словарь границы.",
                    )
                )
                continue

            # Правило 3: приватные сегменты в модуле проекта и приватные имена в from ... import _name
            base_is_private_project = _module_under(base, project_root) and _has_private_segment(base)
            if base_is_private_project:
                violations.append(
                    Violation(
                        category="Приватный доступ",
                        file_label=file_label,
                        line=node.lineno,
                        what=f"импорт из приватного модуля '{base}'",
                        why="клиентский код обязан работать только через публичную поверхность (__all__), не заглядывая за фасад.",
                        how=f"импортируй публичные имена из '{spec.target_module}' или разрешённых модулей SPEC.md.",
                    )
                )
                continue

            private_names_seen = False
            for alias in node.names:
                if alias.name.startswith("_"):
                    private_names_seen = True
                    violations.append(
                        Violation(
                            category="Приватный доступ",
                            file_label=file_label,
                            line=node.lineno,
                            what=f"импорт приватного имени '{alias.name}' из '{base}'",
                            why="имена с префиксом '_' являются внутренней деталью реализации и не входят в публичный контракт.",
                            how=f"убери импорт '{alias.name}' и используй только публичное API.",
                        )
                    )

            # Правило 4: запрет usage.*
            if _module_under(base, "usage") or _module_under(base, usage_top):
                violations.append(
                    Violation(
                        category="Запрещённый импорт",
                        file_label=file_label,
                        line=node.lineno,
                        what=f"импорт из директории сценариев '{base}'",
                        why="в usage/ запрещена собственная библиотека хелперов — обёртки скрывают реальный boilerplate клиента.",
                        how="убери вспомогательный модуль и пиши прямой клиентский Python-код в самом файле сценариев.",
                    )
                )
                continue

            # Правило 4: проверка белого списка для from base import ...
            if is_allowed_module(base):
                # Даже если base разрешён (например, контейнер/пакет), проверим, не протащили ли запрещённый бэкенд именем
                for alias in node.names:
                    full_target = f"{base}.{alias.name}"
                    bad_item = _match_prefix(full_target, spec.forbidden_public_types)
                    if bad_item is not None:
                        violations.append(
                            Violation(
                                category="Запрещённый бэкенд",
                                file_label=file_label,
                                line=node.lineno,
                                what=f"импорт запрещённого бэкенда '{full_target}' (префикс '{bad_item}')",
                                why="клиентский код в usage/ не имеет права зависеть от внутреннего бэкенда из forbidden_public_types.",
                                how="убери импорт бэкенда и используй публичный словарь границы.",
                            )
                        )
                continue

            if is_container_of_allowed(base):
                for alias in node.names:
                    if alias.name.startswith("_") and private_names_seen:
                        continue
                    full_target = f"{base}.{alias.name}"
                    bad_item = _match_prefix(full_target, spec.forbidden_public_types)
                    if bad_item is not None:
                        violations.append(
                            Violation(
                                category="Запрещённый бэкенд",
                                file_label=file_label,
                                line=node.lineno,
                                what=f"импорт запрещённого бэкенда '{full_target}' (префикс '{bad_item}')",
                                why="клиентский код в usage/ не имеет права зависеть от внутреннего бэкенда из forbidden_public_types.",
                                how="убери импорт бэкенда и используй публичный словарь границы.",
                            )
                        )
                    elif not is_allowed_module(full_target):
                        violations.append(
                            Violation(
                                category="Запрещённый импорт",
                                file_label=file_label,
                                line=node.lineno,
                                what=f"импорт '{full_target}' не входит в белый список SPEC.md",
                                why="из пакета-контейнера разрешено импортировать только целевой модуль и листья из allowed_project.",
                                how=(
                                    f"убери '{alias.name}' из импорта; разрешены '{spec.target_module}' "
                                    f"и {spec.allowed_project}."
                                ),
                            )
                        )
            else:
                violations.append(
                    Violation(
                        category="Запрещённый импорт",
                        file_label=file_label,
                        line=node.lineno,
                        what=f"импорт из '{base}' не входит в белый список SPEC.md",
                        why="сценарии usage/ могут использовать только target.module, разрешённые зависимости SPEC.md, stdlib и pytest.",
                        how=(
                            f"убери '{base}' либо используй только '{spec.target_module}', "
                            f"проектные {spec.allowed_project}, внешние {spec.allowed_external}, stdlib и pytest."
                        ),
                    )
                )

    # Правило 5 (часть 2): обращение к typing.Any / typing.cast через модуль или его алиас
    if typing_aliases:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in typing_aliases
                and node.attr in _FORBIDDEN_TYPING_SYMBOLS
            ):
                violations.append(
                    Violation(
                        category="Обход типизации",
                        file_label=file_label,
                        line=node.lineno,
                        what=f"использование '{node.value.id}.{node.attr}'",
                        why="Any и cast маскируют несовпадение типов перед pyright и обесценивают проверку стыковки с сигнатурами.",
                        how=f"убери '{node.value.id}.{node.attr}' и используй точные публичные типы.",
                    )
                )


def _check_private_attributes(tree: ast.Module, file_label: str, violations: list[Violation]) -> None:
    """Правило 3 (часть 2): запрет обращений к одиночно-приватным атрибутам (obj._expr)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_single_private_attr(node.attr):
            violations.append(
                Violation(
                    category="Приватный доступ",
                    file_label=file_label,
                    line=node.lineno,
                    what=f"обращение к приватному атрибуту '.{node.attr}'",
                    why="доступ к приватным полям и методам нарушает запечатывание и привязывает клиента к внутренней реализации.",
                    how=f"убери обращение к '.{node.attr}' и работай только через публичные свойства и методы интерфейса.",
                )
            )


def _check_checklist_traceability(
    tree: ast.Module,
    test_names: list[str],
    comments: list[tuple[int, str]],
    spec: SpecConfig,
    file_label: str,
    violations: list[Violation],
) -> None:
    """Правило 6: каждый id из checklist (R1..Rn) прослеживается в имени теста, docstring или комментарии."""
    docstrings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                docstrings.append(doc)

    searchable_parts = [
        *test_names,
        *docstrings,
        *(text for _, text in comments),
    ]
    haystack = "\n".join(searchable_parts)

    for item_id in spec.checklist_ids:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(item_id)}(?![A-Za-z0-9])", re.IGNORECASE)
        if not pattern.search(haystack):
            violations.append(
                Violation(
                    category="Чеклист ТЗ",
                    file_label=file_label,
                    line=1,
                    what=f"пункт чеклиста '{item_id}' из {spec.spec_path} не прослеживается в файле сценариев",
                    why="каждый пункт R1..Rn из SPEC.md обязан быть покрыт приёмочным сценарием, чтобы функционал не потерялся.",
                    how=f"добавь тест для '{item_id}' и укажи идентификатор в имени теста (test_{item_id.lower()}_...), docstring или комментарии.",
                )
            )


# --- CLI ---------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Статический чекер чистоты usage/ по YAML-заголовку SPEC.md."
    )
    parser.add_argument(
        "specs",
        nargs="+",
        type=Path,
        help="Путь к одному или нескольким файлам SPEC.md (например, workflow/001_harmonics/SPEC.md).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Корень репозитория для разрешения относительных путей target.usage_file (по умолчанию: текущая директория).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exit_code = 0

    for spec_path in args.specs:
        try:
            spec = load_spec(spec_path)
        except SpecError as exc:
            print(f"[USAGE: SPEC] {exc}", file=sys.stderr)
            exit_code = 2
            continue

        violations = check_usage_file(spec, root=args.root)
        if not violations:
            print(f"OK: {spec.usage_file}")
            continue

        for violation in violations:
            print(violation.format())
        if exit_code == 0:
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
