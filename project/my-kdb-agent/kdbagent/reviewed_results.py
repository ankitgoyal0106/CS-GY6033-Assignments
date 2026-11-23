"""Replay source-reviewed table setups for papers already ingested in the lake."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import duckdb
import pdfplumber
from pydantic import BaseModel, Field
import yaml

from kdb_tools.actions import Context, Failed
from kdb_tools.report import Report
from kdb_tools.seed import seed_action, term_path

from . import ingest, lake
from .result_conditions import TableSetup
from .result_tables import ResultTable


class Review(BaseModel):
    paper: str = Field(pattern=r"^\d{4}\.\d{5}$")
    models: set[str] = Field(min_length=1)
    model_names: dict[str, str] = Field(default_factory=dict)
    setup: TableSetup


class Manifest(BaseModel):
    seeds: list[Path] = Field(default_factory=list)
    reviews: list[Review] = Field(min_length=1)


def _seed_missing(ctx: Context, source: Path, apply: bool) -> None:
    spec = yaml.safe_load(source.read_text())
    missing = [term for term in spec["terms"]
               if not (ctx.root / term_path(spec["domain"], term["kind"], term["slug"])).is_file()]
    if not missing:
        return
    if not apply:
        raise ValueError(f"{source.name} has {len(missing)} terms to seed. Use --apply to seed and replay.")
    report = Report("okf-seed", extra={"written": [], "terms": 0, "types": 0})
    # Keep the full spec so a term can refer to another term from the same spec.
    seed_action(ctx, str(source), spec, report)
    report.print(False)
    if report.errors or report.warnings:
        raise ValueError(f"Seeding {source.name} produced findings.")


def _table_facts(
    pdf: Path, table: ResultTable, review: Review, occupied: set[tuple[int, tuple[float, ...]]],
) -> list[ingest.ResultFact]:
    setup = review.setup
    columns = {column.column for column in setup.columns}
    candidates = [cell for cell in table.cells if not cell.aggregate]
    if not review.models <= {cell.model for cell in candidates} or not review.model_names.keys() <= review.models:
        raise ValueError("Reviewed model labels do not match the table.")
    if not columns or not columns <= {cell.column for cell in candidates}:
        raise ValueError("Reviewed columns do not match the table.")

    matching = [
        cell for cell in candidates if cell.model in review.models and cell.column in columns
        and not any(cell.page == page and all(abs(a - b) <= 1 for a, b in zip(cell.bbox, box))
                    for page, box in occupied)
    ]
    if not matching:
        return []
    narrowed = replace(table, cells=tuple(cell for cell in candidates if cell.column in columns))
    pages = sorted({table.page, *(ref.page for ref in setup.evidence)})
    chunk = ingest.PdfChunk(pdf, [table.page], tables=[narrowed], setup_pages=pages)
    selected_boxes = {cell.bbox for cell in matching}
    facts = [fact for fact in ingest.table_results(chunk, ingest.ChunkFacts(table_setups=[setup]), set())
             if tuple(fact.cell_bbox) in selected_boxes]
    if len(facts) != len(matching):
        raise ValueError("A reviewed score cell did not produce a grounded result candidate.")
    occupied.update((cell.page, cell.bbox) for cell in matching)
    return [fact.model_copy(update={"model": review.model_names.get(fact.model, fact.model)}) for fact in facts]


def _prepare(ctx: Context, manifest: Manifest) -> list[tuple[ingest.Paper, list[ingest.ResultFact]]]:
    reviews_by_paper = {}
    seen = set()
    for review in manifest.reviews:
        setup = review.setup
        key = (review.paper, setup.page, setup.table.casefold(), setup.section)
        if key in seen:
            raise ValueError(f"Duplicate reviewed table {key}.")
        seen.add(key)
        reviews_by_paper.setdefault(review.paper, []).append(review)

    batch = []
    for paper_id, reviews in reviews_by_paper.items():
        pdf = ctx.root / "papers" / f"{paper_id}.pdf"
        paper = ingest.Paper(pdf, ingest.sha256_of(pdf.read_bytes()))
        registered = ctx.lake.con.execute("SELECT media FROM papers WHERE arxiv_id = ?", [paper_id]).fetchall()
        if registered != [(paper.sha256,)]:
            raise ValueError(f"Ingest the registered version of {paper_id} first.")
        occupied = ingest.written_result_cells(ctx, paper)
        facts = []
        with pdfplumber.open(pdf) as doc:
            for review in reviews:
                setup = review.setup
                if not 1 <= setup.page <= len(doc.pages):
                    raise ValueError(f"{paper_id}: PDF page {setup.page} is outside the document.")
                matches = [
                    table for table in ingest.extract_result_tables(doc.pages[setup.page - 1])
                    if table.label.casefold() == setup.table.casefold() and table.section == setup.section
                ]
                if len(matches) != 1:
                    raise ValueError(f"{paper_id} page {setup.page}: could not identify {setup.table}.")
                selected = _table_facts(pdf, matches[0], review, occupied)
                facts.extend(selected)
                print(f"{paper_id} page {setup.page} {setup.table}: {len(selected)} new cells.")
        if facts:
            grounded = [(fact, ingest.locate_evidence(ctx, paper, fact)) for fact in facts]
            if len(ingest.build_result_rows(ctx, paper, grounded, {}, [])) != len(facts):
                raise ValueError(f"{paper_id}: some reviewed cells are missing required result fields.")
            batch.append((paper, facts))
    return batch


def replay(ctx: Context, source: Path, *, apply: bool) -> None:
    manifest = Manifest.model_validate_json(source.read_text())
    for spec in manifest.seeds:
        _seed_missing(ctx, source.parent / spec, apply)
    batch = _prepare(ctx, manifest)
    count = sum(len(facts) for _, facts in batch)
    if not apply or not count:
        print(f"{count} reviewed results ready to add.")
        return
    for paper, facts in batch:
        rows = ingest.write_rows(ctx, paper, facts)
        if sum(path.startswith("results/") for path in rows) != len(facts):
            raise ValueError(f"{paper.arxiv_id}: unexpected number of written results.")
        checked = ingest.check(ctx, rows)
        if checked.errors or checked.warnings:
            findings = checked.errors + checked.warnings
            raise Failed([f"{finding.rule} {finding.path}: {finding.message}" for finding in findings])
    print(f"Added {count} reviewed results.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--kdb", type=Path)
    parser.add_argument("--apply", action="store_true", help="seed missing terms and write reviewed results")
    args = parser.parse_args()
    config = args.config or lake.find_config()
    root = args.kdb or config.resolve().parent / "kdb"
    try:
        ctx = lake.open_context(config, root)
        try:
            replay(ctx, args.manifest, apply=args.apply)
        finally:
            ctx.lake.close()
    except (ValueError, OSError, Failed, lake.LakeError, duckdb.Error) as exc:
        print(f"reviewed results: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
