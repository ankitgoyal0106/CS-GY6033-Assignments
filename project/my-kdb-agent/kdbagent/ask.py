"""ask "<question>": answer from your lake alone, citing evidence for every sentence.

The agent searches rows in the lake, and every answer claim names the row and evidence
entries that support it. The validator sends back a claim
whose row or evidence entry does not exist. The agent cannot write: it has no action tools.

The CLI can save the validated answer as an Analysis after the agent finishes.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Annotated

from kdb_tools import ground
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.media import lookup
from kdb_tools.report import Report
from kdb_tools.tools import KdbTools, ToolInputError
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent, AgentRunResult, ModelRetry, RunContext

from .ingest import known_entity_labels, resolve_ontology_iri, result_term_folders
from .request_guard import request_size_guard

INSTRUCTIONS = """\
Answer the question using only rows and evidence returned by the lake tools.

For scores or benchmark comparisons, start with search_results and supply all applicable model,
suite, and benchmark filters known from the question. For other questions, use narrow exact filters with
query_objects. Use list_classes when you need a class IRI. Use get_object to read evidence
for promising rows. It returns a window of evidence; use its next_evidence_offset to read
another window when needed. Evidence entries keep their original indexes.
Reuse tool results that already answer the question. If a query returns nothing, check other known
names or identifiers before concluding that the lake lacks the information.

Keep papers, model variants, benchmark suites, metrics, and evaluation setups distinct. When a
question names a paper or table, use results and evidence from that source. Report each result
with the relevant metric, units, and setup. For a comparison, use a separate claim for each
supporting row. A ranking requires coverage of the relevant results.

Write one sentence per claim. Give the exact row IRI and the zero-based indexes of the evidence
entries that directly support that sentence. For a name expansion or definition, select an
entry that spells it out. For a score, select the entry that records that score.

If the retrieved evidence cannot answer the question, set answerable to false, return no
claims, and use note to say which information is missing from the lake.
"""


RESULT_CLASS = "https://kdb.aegean.ai/vla/classes/result"
ANALYSIS_CLASS = "https://kdb.aegean.ai/vla/classes/analysis"
ROW_LIMIT = 8
EVIDENCE_LIMIT = 6
TEXT_LIMIT = 400
RowLimit = Annotated[int, Field(ge=1, le=ROW_LIMIT)]
EvidenceOffset = Annotated[int, Field(ge=0)]


def _short_text(value):
    return value[:TEXT_LIMIT] + "…" if isinstance(value, str) and len(value) > TEXT_LIMIT else value


def _row_summary(row: dict) -> dict:
    fields = ("iri", "title", "type", "aliases", "description", "arxiv_id", "media", "model",
              "dataset", "task", "benchmark", "suite", "embodiment", "perturbation",
              "metric", "value", "trials", "trials_reported", "role", "collection", "embodiments",
              "tasks", "modalities", "model_class", "version", "claim", "disputed_by", "question", "answer")
    summary = {field: _short_text(row[field]) for field in fields if row.get(field) is not None}
    for field, value in summary.items():
        if isinstance(value, list):
            summary[field] = [_short_text(item) for item in value[:ROW_LIMIT]]
    summary["evidence_count"] = len(row.get("evidence") or [])
    return summary


def _summaries(tools: KdbTools, class_iri: str, where: dict[str, str], limit: int) -> dict:
    rows = tools.query_objects(class_iri, where, limit + 1)
    return {"rows": [_row_summary(row) for row in rows[:limit]], "more": len(rows) > limit}


def _result_filters(ctx: Context, model: str | None, benchmark: str | None, suite: str | None) -> dict[str, str]:
    filters = {}
    if model:
        labels = known_entity_labels(ctx, "models", {})
        matches = labels.get(normalize_name(model), set())
        if any(model in iris for iris in labels.values()):
            matches = {model}
        if len(matches) != 1:
            raise ToolInputError(f"Model {model!r} did not identify exactly one stored row. Use its title, alias, or IRI.")
        filters["model"] = next(iter(matches))

    folders = result_term_folders(ctx.root)
    for field, label in (("benchmark", benchmark), ("suite", suite)):
        if label:
            folder, *extensions = folders[field]
            try:
                filters[field] = resolve_ontology_iri(ctx.root / "ontology", folder, label, *extensions)
            except ValueError as exc:
                raise ToolInputError(str(exc)) from exc
    if not filters:
        raise ToolInputError("Supply a model, benchmark, or suite to search for results.")
    return filters


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, what is missing")


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
    return wrapped


def make_agent(model, settings: dict | None = None, retries: int = 2) -> Agent[KdbTools, Answer]:
    """Build the read-only ask agent with bounded row and evidence lookups."""
    agent = Agent(model, deps_type=KdbTools, output_type=Answer, instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None)

    @agent.tool
    @_retry
    def list_classes(ctx: RunContext[KdbTools]) -> list[dict]:
        """Every class with its status and the table that holds its rows."""
        return ctx.deps.list_classes()

    # These tools share the run's DuckDB connection, so their reads cannot overlap.
    @agent.tool(sequential=True)
    @_retry
    def query_objects(ctx: RunContext[KdbTools], class_iri: str, where: dict[str, str] | None = None,
                      limit: RowLimit = 5) -> dict:
        """Summarize rows whose fields equal where, with a flag if there are more matches."""
        return _summaries(ctx.deps, class_iri, where or {}, limit)

    @agent.tool(sequential=True)
    @_retry
    def search_results(ctx: RunContext[KdbTools], model: str | None = None, benchmark: str | None = None,
                       suite: str | None = None, limit: RowLimit = 8) -> dict:
        """Find scores by model, benchmark, or suite using a stored title, alias, or IRI."""
        if ctx.deps.ctx is None:
            raise ToolInputError("Result search requires a lake.")
        filters = _result_filters(ctx.deps.ctx, model, benchmark, suite)
        return _summaries(ctx.deps, RESULT_CLASS, filters, limit)

    @agent.tool(sequential=True)
    @_retry
    def get_object(ctx: RunContext[KdbTools], iri: str, evidence_offset: EvidenceOffset = 0) -> dict | None:
        """Read a row summary and up to six evidence entries, with their original indexes."""
        row = ctx.deps.get_object(iri)
        if row is None:
            return None
        references = row.get("evidence") or []
        end = evidence_offset + EVIDENCE_LIMIT
        evidence = [
            {"index": index,
             **{key: _short_text(ref[key]) for key in ("sha256", "page", "quote", "value") if key in ref}}
            for index, ref in enumerate(references[evidence_offset:end], evidence_offset)
        ]
        return {
            **_row_summary(row),
            "evidence": evidence,
            "next_evidence_offset": end if end < len(references) else None,
        }

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[KdbTools], answer: Answer) -> Answer:
        for c in answer.claims:
            row = ctx.deps.get_object(c.object)
            if row is None:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist")
            entries = row.get("evidence") or []
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                raise ModelRetry(f"{c.object} has no {', '.join(unknown)}; it has {len(entries)} evidence entries")
        return answer

    return agent


def run_answer(
    agent: Agent[KdbTools, Answer], ctx: Context, question: str, *, context: int = 32768,
) -> AgentRunResult[Answer]:
    return agent.run_sync(
        question,
        deps=KdbTools(ctx.root, ctx=ctx),
        capabilities=[request_size_guard(context, compact_lookups=("query_objects", "search_results"))],
    )


def answer(agent: Agent[KdbTools, Answer], ctx: Context, question: str, *, context: int = 32768) -> Answer:
    return run_answer(agent, ctx, question, context=context).output


def render_answer(answer: Answer, ctx: Context) -> tuple[str, list[dict]]:
    """Render the answer and capture the exact evidence locations it cited."""
    if not answer.answerable or not answer.claims:
        return answer.note or "The lake has no evidence to answer this question.", []

    tools = KdbTools(ctx.root, ctx=ctx)
    sections = []
    citations = []
    for claim in answer.claims:
        lines = [claim.text]
        for index, entry in cited_entries(tools, claim):
            if entry is None:
                lines.append(f"  Evidence entry {index} is unavailable for {claim.object}.")
                continue
            source, arxiv_id = _citation_source(ctx, entry["sha256"])
            lines.append(_format_citation(source, entry))
            citations.append({
                "row_iri": claim.object,
                "evidence_index": index,
                "arxiv_id": arxiv_id,
                "source": source,
                "evidence": entry,
            })
        sections.append("\n".join(lines))
    return "\n\n".join(sections), citations


def format_answer(answer: Answer, ctx: Context) -> str:
    return render_answer(answer, ctx)[0]


def cited_entries(tools: KdbTools, claim: Claim):
    row = tools.get_object(claim.object) or {}
    entries = row.get("evidence") or []
    for index in dict.fromkeys(claim.evidence):
        yield index, entries[index] if 0 <= index < len(entries) else None


def save_answer(answer: Answer, ctx: Context, question: str) -> str | None:
    """Store an answer and the source evidence selected by its claims."""
    if not answer.answerable or not answer.claims:
        return None

    tools = KdbTools(ctx.root, ctx=ctx)
    evidence = {}
    for claim in answer.claims:
        for index, entry in cited_entries(tools, claim):
            if entry is None:
                raise Failed([f"Evidence entry {index} is unavailable for {claim.object}."])
            evidence[json.dumps(entry, sort_keys=True)] = entry

    row = {
        "title": question,
        "question": question,
        "answer": "\n".join(claim.text for claim in answer.claims),
        "drew_on": list(dict.fromkeys(claim.object for claim in answer.claims)),
        "evidence": list(evidence.values()),
    }
    digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode("utf-8")).hexdigest()
    iri = row["iri"] = f"{ctx.iri_base}analyses/{digest}"
    params = {"class_iri": ANALYSIS_CLASS, "rows": [row]}
    action = UpsertObjects()
    plan = action.dry_run(ctx, params)

    report = Report("okf-ground")
    with TemporaryDirectory(prefix="kdb-analysis-") as folder:
        media = ground.Media(ctx.lake, ctx.store, Path(folder))
        library = ground.Library()
        try:
            checked = ground.check_value(media, library, "evidence", row["evidence"], f"analyses/{iri}", report)
        finally:
            library.close()
    if report.errors:
        raise Failed([f"{finding.rule}: {finding.message}" for finding in report.findings if finding.level == "error"])
    if checked != len(evidence):
        raise Failed(["Some cited evidence could not be grounded."])

    action.submit(ctx, params, plan)
    return iri


def _citation_source(ctx: Context, sha256: str) -> tuple[str, str | None]:
    paper = ctx.lake.con.execute(
        "SELECT title, arxiv_id FROM papers WHERE media = ? ORDER BY iri LIMIT 1",
        [sha256],
    ).fetchone()
    if paper is not None:
        title, arxiv_id = paper
        return (f"{title} (arXiv:{arxiv_id})" if arxiv_id else title), arxiv_id
    media = lookup(ctx.lake, sha256) or {}
    name = media.get("name") or sha256
    arxiv_id = Path(name).stem
    return name, arxiv_id if re.fullmatch(r"[0-9]{4}\.[0-9]{5}", arxiv_id) else None


def _format_citation(source: str, entry: dict) -> str:
    citation = f"  {source}, PDF page {entry['page']}"
    if "quote" in entry:
        return f'{citation}\n    "{entry["quote"]}"'
    return f"{citation}\n    Printed value: {entry['value']}"


def format_citation(ctx: Context, entry: dict) -> str:
    source, _ = _citation_source(ctx, entry["sha256"])
    return _format_citation(source, entry)
