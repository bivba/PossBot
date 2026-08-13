"""
LLM-вики канала — слой накопленного лора (по мотивам концепции "LLM wiki" Карпаты).

Идея (Karpathy): долгая память агента — это не сырой лог и не RAG-поиск,
а вики, которую ведёт сам LLM: небольшие связанные markdown-страницы,
которые агент находит через индекс и переписывает по мере появления
новых знаний ("знание накапливается, а не переискивается"). Здесь:

  - Сырой источник — лог сообщений чата за стрим (ChatMemory.session_log).
  - Вики — ai_wiki/*.md: события стримов, мемы, истории зрителей.
  - Схема (правила ведения) — WIKI_UPDATE_PROMPT в ai_agent.py.

Два набора инструментов (OpenAI tool-calling):
  - READ_TOOLS (wiki_read_page) — для чат-агента: читает лор, когда
    сообщение зрителя отсылает к прошлым событиям.
  - UPDATE_TOOLS (read + wiki_write_page + wiki_delete_page) — для
    агента-хранителя, который в конце стрима / при закрытии приложения
    переносит события из лога чата в вики.

Формат страницы: первая строка "# Заголовок", вторая — описание одним
предложением (попадает в индекс), дальше тело. Ссылки между страницами —
[[имя-страницы]]. Служебный _log.md — хроника обновлений (не страница).
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("music-bot.ai.wiki")

_WIKI_DIR = Path("ai_wiki")
_LOG_FILE = "_log.md"      # хроника обновлений; "_" исключает конфликт со слагами

_PAGE_MAX_CHARS = 6000     # максимум символов на страницу
_MAX_PAGES = 80            # максимум страниц в вики
_READ_MAX_PAGES = 5        # столько страниц можно прочитать одним вызовом
_READ_TOTAL_CHARS = 12000  # суммарный лимит выдачи read-инструмента
_INDEX_DESC_LEN = 160      # длина описания страницы в индексе


def _slugify(name: str) -> str:
    """Имя страницы -> безопасный слаг файла: латиница/кириллица, цифры, дефисы."""
    name = (name or "").strip().lower().replace("ё", "е")
    name = re.sub(r"[\s_]+", "-", name)
    name = re.sub(r"[^a-z0-9а-я-]", "", name)
    name = re.sub(r"-{2,}", "-", name).strip("-")
    return name[:60]


class LoreWiki:
    """Хранилище вики: markdown-страницы в ai_wiki/ + индекс + хроника правок."""

    def __init__(self, root: Path = _WIKI_DIR) -> None:
        self.root = root
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except Exception:
            logger.exception("Вики: не удалось создать директорию %s", root)

    # ---------- чтение ----------

    def page_names(self) -> list[str]:
        try:
            return sorted(
                p.stem for p in self.root.glob("*.md") if not p.name.startswith("_")
            )
        except Exception:
            logger.exception("Вики: не удалось прочитать список страниц")
            return []

    def read_page(self, name: str) -> str | None:
        slug = _slugify(name)
        if not slug:
            return None
        path = self.root / f"{slug}.md"
        if not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except Exception:
            logger.exception("Вики: не удалось прочитать страницу %s", slug)
            return None

    def _page_summary(self, slug: str) -> str:
        """Описание для индекса: вторая непустая строка страницы (или заголовок)."""
        text = self.read_page(slug) or ""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return ""
        title = lines[0].lstrip("#").strip()
        desc = lines[1] if len(lines) > 1 else ""
        summary = desc if desc and not desc.startswith("#") else title
        return summary[:_INDEX_DESC_LEN]

    def index_text(self) -> str:
        """Индекс вики для промпта: '- слаг — описание' по строке на страницу."""
        lines = []
        for slug in self.page_names():
            summary = self._page_summary(slug)
            lines.append(f"- {slug} — {summary}" if summary else f"- {slug}")
        return "\n".join(lines)

    def read_pages_for_tool(self, pages) -> str:
        """Результат wiki_read_page: содержимое запрошенных страниц одной строкой."""
        if isinstance(pages, str):
            pages = [pages]
        if not isinstance(pages, list) or not pages:
            return "Ошибка: укажи имена страниц в параметре pages (список строк)."
        parts: list[str] = []
        total = 0
        for raw in pages[:_READ_MAX_PAGES]:
            slug = _slugify(str(raw))
            content = self.read_page(slug)
            if content is None:
                existing = ", ".join(self.page_names()) or "нет ни одной"
                parts.append(f"[Страницы '{raw}' нет. Существующие страницы: {existing}]")
                continue
            content = content.strip()[: _PAGE_MAX_CHARS]
            if total + len(content) > _READ_TOTAL_CHARS:
                content = content[: max(0, _READ_TOTAL_CHARS - total)]
                if not content:
                    parts.append("[Лимит объёма чтения исчерпан]")
                    break
            total += len(content)
            parts.append(f"=== Страница: {slug} ===\n{content}")
        return "\n\n".join(parts)

    # ---------- запись ----------

    def write_page(self, name: str, content: str) -> str:
        slug = _slugify(name)
        if not slug:
            return f"Ошибка: невалидное имя страницы '{name}'. Разрешены буквы, цифры и дефисы."
        content = (content or "").strip()
        if not content:
            return "Ошибка: пустое содержимое страницы."
        path = self.root / f"{slug}.md"
        is_new = not path.exists()
        if is_new and len(self.page_names()) >= _MAX_PAGES:
            return f"Ошибка: в вики уже {_MAX_PAGES} страниц. Обновляй или объединяй существующие."
        if len(content) > _PAGE_MAX_CHARS:
            content = content[:_PAGE_MAX_CHARS].rstrip()
        try:
            path.write_text(content + "\n", encoding="utf-8")
        except Exception:
            logger.exception("Вики: не удалось записать страницу %s", slug)
            return f"Ошибка: не удалось записать страницу '{slug}'."
        logger.info("Вики: страница '%s' %s (%d символов)", slug, "создана" if is_new else "обновлена", len(content))
        return f"Страница '{slug}' {'создана' if is_new else 'обновлена'} ({len(content)} символов)."

    def delete_page(self, name: str) -> str:
        slug = _slugify(name)
        path = self.root / f"{slug}.md"
        if not slug or not path.is_file():
            return f"Ошибка: страницы '{name}' не существует."
        try:
            path.unlink()
        except Exception:
            logger.exception("Вики: не удалось удалить страницу %s", slug)
            return f"Ошибка: не удалось удалить страницу '{slug}'."
        logger.info("Вики: страница '%s' удалена", slug)
        return f"Страница '{slug}' удалена."

    def append_log(self, entry: str) -> None:
        """Хроника обновлений вики (_log.md) — по строке на сессию обновления."""
        try:
            with open(self.root / _LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"- {datetime.now():%Y-%m-%d %H:%M} — {entry}\n")
        except Exception:
            logger.exception("Вики: не удалось записать в хронику")


# =========================================
# ИНСТРУМЕНТЫ (OpenAI tool-calling)
# =========================================

_READ_TOOL = {
    "type": "function",
    "function": {
        "name": "wiki_read_page",
        "description": (
            "Прочитать страницы вики канала — накопленный лор: события прошлых "
            "стримов, мемы, внутренние шутки, истории зрителей. Используй, когда "
            "сообщение отсылает к прошлым событиям или лору, которых нет в последних "
            "сообщениях чата. Список существующих страниц дан в контексте "
            "(раздел 'Вики канала'); если раздела нет — вики пока пуста."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pages": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"Имена страниц из индекса (1-{_READ_MAX_PAGES} за раз)",
                },
            },
            "required": ["pages"],
        },
    },
}

_WRITE_TOOL = {
    "type": "function",
    "function": {
        "name": "wiki_write_page",
        "description": (
            "Создать или полностью перезаписать страницу вики. Передавай ПОЛНЫЙ новый "
            "текст страницы (старый будет заменён целиком). Формат: первая строка "
            "'# Заголовок', вторая — описание одним предложением (попадёт в индекс), "
            "дальше тело. Ссылки на другие страницы — [[имя-страницы]]."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Имя страницы (слаг): буквы, цифры, дефисы. Например 'мем-краник' или 'зритель-vasya'",
                },
                "content": {
                    "type": "string",
                    "description": f"Полный markdown-текст страницы (до {_PAGE_MAX_CHARS} символов)",
                },
            },
            "required": ["name", "content"],
        },
    },
}

_DELETE_TOOL = {
    "type": "function",
    "function": {
        "name": "wiki_delete_page",
        "description": "Удалить устаревшую/мёртвую страницу вики (когда лор больше не актуален или слит в другую страницу).",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Имя (слаг) удаляемой страницы"},
            },
            "required": ["name"],
        },
    },
}

# Набор для чат-агента (только чтение)
READ_TOOLS = [_READ_TOOL]
# Набор для агента-хранителя (чтение + запись + удаление)
UPDATE_TOOLS = [_READ_TOOL, _WRITE_TOOL, _DELETE_TOOL]


def handle_wiki_tool(wiki: LoreWiki, name: str, args: dict) -> str | None:
    """Исполняет вики-инструмент по имени. None — если инструмент не вики-шный."""
    if name == "wiki_read_page":
        return wiki.read_pages_for_tool(args.get("pages"))
    if name == "wiki_write_page":
        return wiki.write_page(str(args.get("name", "")), str(args.get("content", "")))
    if name == "wiki_delete_page":
        return wiki.delete_page(str(args.get("name", "")))
    return None
