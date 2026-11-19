from pathlib import Path

import pdfplumber
import pytest
from fpdf import FPDF
from kdb_tools.locate import find_quote

from kdbagent import ingest
from kdbagent.result_tables import extract_result_tables


PAPERS = Path(__file__).resolve().parents[1] / "kdb" / "papers"


@pytest.mark.parametrize(
    ("paper", "page_number", "label", "columns", "matrix"),
    [
        (
            "2409.12514", 4, "Table II",
            ("PlaceTennis", "FlipMug", "StackCubes", "CloseDrawer", "OpenBox", "Avg."),
            {
                "Diffusion Policy": (16.7, 30, 3.3, 73.3, 53.3, 35.3),
                "Multimodal Diffusion": (23.3, 13.3, 6.7, 36.7, 10.0, 18.0),
                "OpenVLA": (83.3, 51.7, 40, 85, 81.7, 68.3),
                "TinyVLA-S": (8.3, 6.7, 6.7, 60, 35, 23.3),
                "TinyVLA-B": (76.7, 76.7, 71.7, 81.7, 80, 77.4),
                "TinyVLA-H": (90, 98.3, 98.3, 96.7, 86.7, 94.0),
            },
        ),
        (
            "2212.06817", 10, "Table 2",
            ("Seen Tasks", "Unseen Tasks", "Distractors", "Backgrounds"),
            {
                "Gato": (65, 52, 43, 35),
                "BC-Z": (72, 19, 47, 41),
                "BC-Z XL": (56, 43, 23, 35),
                "RT-1": (97, 76, 83, 59),
            },
        ),
    ],
)
def test_ruled_table_preserves_every_model_column_and_score(paper, page_number, label, columns, matrix):
    path = PAPERS / f"{paper}.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")
    with pdfplumber.open(path) as document:
        page = document.pages[page_number - 1]
        matches = [table for table in extract_result_tables(page) if table.label == label]
        assert len(matches) == 1
        table = matches[0]
        expected = {(model, column): value for model, row in matrix.items() for column, value in zip(columns, row)}
        assert {(c.model, c.column): c.value for c in table.cells} == expected
        assert len(table.cells) == len(expected)
        assert len({c.bbox for c in table.cells}) == len(expected)
        for cell in table.cells:
            assert cell.page == page_number
            assert list(cell.bbox) in find_quote(page, cell.quote)
            assert cell.aggregate == (cell.column == "Avg.")


def test_tables_side_by_side_keep_their_own_cells(tmp_path):
    path = tmp_path / "paired.pdf"
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for left, number, model, values in [(50, 1, "Alpha", (10, 20)), (320, 2, "Beta", (30, 40))]:
        pdf.text(left, 62, f"Table {number}: Success rates")
        for y in (70, 90, 112):
            pdf.line(left, y, left + 205, y)
        pdf.text(left + 4, 83, "Model")
        pdf.text(left + 100, 83, "Pick")
        pdf.text(left + 160, 83, "Stack")
        pdf.text(left + 4, 104, model)
        pdf.text(left + 106, 104, str(values[0]))
        pdf.text(left + 169, 104, str(values[1]))
    pdf.output(path)

    with pdfplumber.open(path) as document:
        tables = extract_result_tables(document.pages[0])
    assert {table.label: [(cell.model, cell.column, cell.value) for cell in table.cells] for table in tables} == {
        "Table 1": [("Alpha", "Pick", 10), ("Alpha", "Stack", 20)],
        "Table 2": [("Beta", "Pick", 30), ("Beta", "Stack", 40)],
    }


def test_ingest_chunk_includes_table_layout_when_it_fits():
    path = PAPERS / "2409.12514.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")

    def page_four_prompt(context):
        return next(prompt for chunk, prompt in ingest.pdf_chunks(path, context=context) if 4 in chunk.pages)

    prompt = page_four_prompt(32768)
    assert "Structured TABLE II:" in prompt
    assert "FlipMug: 98.3 @ [333.72, 617.43, 347.13, 625.1]" in prompt
    assert "StackCubes: 98.3 @ [380.85, 617.43, 394.26, 625.1]" in prompt
    assert "Avg. (aggregate): 94.0" in prompt
    assert ingest.RESULT_TABLE_CAPTION.search("TABLE II: Quantitative results in real-world experiments.")

    limit = 10000
    fallback = page_four_prompt(limit)
    assert "=== page 4 ===" in fallback
    assert "Structured TABLE II:" not in fallback
