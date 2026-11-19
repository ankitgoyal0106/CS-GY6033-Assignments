"""Recover cells from captioned PDF result tables with horizontal rules."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
import re

from pdfplumber.page import Page
from pdfplumber.utils import cluster_objects

TABLE_NUMBER = r"(?:[A-Z]?\d+(?:\.\d+)*|[IVXLCDM]+)"
_CAPTION = re.compile(rf"^Table\s+({TABLE_NUMBER})\s*[:.](?:\s|$)", re.IGNORECASE)
_EVALUATION = re.compile(
    r"\b(results?|performance|success rates?|accuracy|scores?|evaluation|compar(?:e|ing|ison))\b",
    re.IGNORECASE,
)
_SCORE = re.compile(r"(?P<point>[−+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:±\d+(?:\.\d+)?)?%?")
_MODEL_HEADERS = {"model", "models", "method", "methods", "policy", "algorithm"}
_NON_SCORE_HEADERS = {"param", "params", "parameters", "trials", "episodes", "samples", "rank", "count"}
_AGGREGATE_HEADERS = {"avg", "average", "overall", "mean"}
_CITATION = re.compile(r"\s*(?:\[\d+(?:\s*,\s*\d+)*\]|\([^()]*,\s*\d{4}[a-z]?\)|\(ours\))$", re.I)

Word = dict


@dataclass(frozen=True)
class ResultCell:
    model: str
    column: str
    value: float
    quote: str
    page: int
    bbox: tuple[float, float, float, float]
    aggregate: bool = False


@dataclass(frozen=True)
class ResultTable:
    label: str
    caption: str
    page: int
    cells: tuple[ResultCell, ...]


def _lines(words: list[Word]) -> list[list[Word]]:
    return [sorted(line, key=lambda word: word["x0"]) for line in cluster_objects(words, "top", 2)]


def _center(word: Word) -> float:
    return (word["x0"] + word["x1"]) / 2


def _text(words: list[Word]) -> str:
    return " ".join(word["text"] for word in words)


def _caption(
    lines: list[list[Word]], left: float, right: float, top: float, bottom: float, width: float,
) -> tuple[str, str] | None:
    matches = []
    limit = width / 2 if right < width / 2 else width
    for line in lines:
        words = [word for word in line if left - 24 <= word["x0"] < limit]
        if not words or abs(words[0]["x0"] - left) > 24:
            continue
        y = words[0]["top"]
        gap = top - y if y < top else y - bottom
        if not 0 <= gap <= 65:
            continue
        text = _text(words)
        match = _CAPTION.match(text)
        if match and _EVALUATION.search(text[match.end():]):
            matches.append((gap, f"Table {match[1].upper()}", text))
    if matches:
        _, label, caption = min(matches)
        return label, caption
    return None


def _model(row: list[Word], first_score: Word) -> str:
    words = []
    for word in row:
        if word is first_score:
            break
        # A new field such as a parameter count after the model label.
        if words and word["x0"] - words[-1]["x1"] > 11:
            break
        words.append(word)
    return _CITATION.sub("", _text(words)).strip()


def _read_cells(
    page: Page, header: list[Word], rows: list[list[Word]],
) -> tuple[ResultCell, ...]:
    numeric = [[(word, _SCORE.fullmatch(word["text"])) for word in row] for row in rows]
    numeric = [[(word, match) for word, match in row if match] for row in numeric]
    if not numeric or len(numeric[0]) < 2:
        return ()
    centers = [_center(word) for word, _ in numeric[0]]
    spacing = min(b - a for a, b in zip(centers, centers[1:]))
    if spacing < 12:
        return ()
    if any(
        len(row) != len(centers)
        or any(abs(_center(word) - x) > spacing / 3 for (word, _), x in zip(row, centers))
        for row in numeric
    ):
        return ()

    headings = [[] for _ in centers]
    for word in header:
        x = _center(word)
        if x >= centers[0] - (centers[1] - centers[0]) / 2:
            column = min(range(len(centers)), key=lambda i: abs(x - centers[i]))
            headings[column].append(word)
    labels = [_text(words) for words in headings]
    if any(not label for label in labels) or len(set(labels)) != len(labels):
        return ()

    cells = []
    for row, numbers in zip(rows, numeric):
        model = _model(row, numbers[0][0])
        if not model:
            return ()
        for label, (word, match) in zip(labels, numbers):
            name = label.casefold().rstrip(".")
            if name in _NON_SCORE_HEADERS:
                continue
            quote = match["point"]
            chars = word["chars"][:len(quote)]
            bbox = tuple(round(pos, 2) for pos in (
                min(char["x0"] for char in chars), min(char["y0"] for char in chars),
                max(char["x1"] for char in chars), max(char["y1"] for char in chars),
            ))
            cells.append(ResultCell(
                model, label, float(quote.replace("−", "-")), quote, page.page_number, bbox,
                aggregate=name in _AGGREGATE_HEADERS,
            ))
    return tuple(cells)


def extract_result_tables(page: Page) -> list[ResultTable]:
    """Find ruled tables with aligned numeric columns and a nearby caption."""
    spans = defaultdict(set)
    for edge in page.horizontal_edges:
        left, right = round(edge["x0"]), round(edge["x1"])
        if right - left >= 70:
            spans[left, right].add(round(edge["top"], 2))
    if not any(len(edges) >= 3 for edges in spans.values()):
        return []

    words = page.extract_words(x_tolerance=1, return_chars=True)
    lines = _lines(words)
    if not any(re.search(r"\btable\b", _text(line), re.I) for line in lines):
        return []

    tables = []
    for (left, right), edges in spans.items():
        if len(edges) < 3:
            continue
        rules = sorted(edges)
        aligned = _lines([word for word in words if left - 1 <= word["x0"] and word["x1"] <= right + 1])
        for i in range(len(rules) - 2):
            top, separator = rules[i:i + 2]
            header = next(
                (line for line in reversed(aligned)
                 if top < line[0]["top"] < separator
                 and line[0]["text"].casefold() in _MODEL_HEADERS),
                None,
            )
            if header is None:
                continue

            rows = []
            cells = ()
            bottom = separator
            for rule in rules[i + 2:]:
                band = [line for line in aligned if bottom < line[0]["top"] < rule]
                if not band:
                    break
                candidate = _read_cells(page, header, rows + band)
                if not candidate:
                    break
                rows.extend(band)
                cells = candidate
                bottom = rule
            caption = _caption(lines, left, right, top, bottom, page.width)
            if cells and caption:
                tables.append(ResultTable(*caption, page.page_number, cells))

    return tables


def render_result_tables(tables: list[ResultTable]) -> str:
    """Compact layout for the model, with point estimates and exact PDF boxes."""
    blocks = []
    for table in tables:
        rows = [
            f"Structured {table.caption}",
            "Each cell is quoted as value @ [x0,y0,x1,y1]. Coordinates use the PDF bottom-left origin.",
        ]
        for model, cells in groupby(table.cells, key=lambda cell: cell.model):
            entries = [
                f"{cell.column}{' (aggregate)' if cell.aggregate else ''}: "
                f"{cell.quote} @ {list(cell.bbox)}"
                for cell in cells
            ]
            rows.append(f"{model} | " + " | ".join(entries))
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks)
