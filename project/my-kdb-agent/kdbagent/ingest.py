"""ingest <pdf>: read one paper and add what it says to your lake.

What the starter does: it registers the PDF in the lake's media table with the RegisterMedia
action, so every row can cite it by its sha256. Then it reads the paper a few pages at a time with
the extraction agent from kdb-tools, whose output is your typed facts. Every fact is a
kdb_tools.agent.Quote, so the agent sends back any quote that is not on the page it names. Last,
it checks the rows you wrote with okf-validate and okf-ground.

What is yours: better instructions, how pages are chunked, table cells, ontology terms, aliases,
contested claims, and write_rows, which turns the facts into rows of the VLA tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia
from kdb_tools.agent import Chunk, Quote, extraction_agent, pdf_chunks
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from kdb_tools.annotate import highlight
import re
import json
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
import hashlib
from pydantic_ai import ModelRetry
from pydantic_ai.capabilities import Hooks


class Fact(Quote):
    entity: str = Field(
        description="the model, dataset or benchmark the sentence is about, named as the paper names it"
    )
    kind: Literal["model", "dataset", "benchmark"]
    sentence: str = Field(description="one sentence in your own words that the quote supports")


class ModelFact(Quote):
    name: str
    aliases: list[str] = Field(default_factory=list)
    description: str | None = None
    model_class: str | None = None


class DatasetFact(Quote):
    name: str
    aliases: list[str] = Field(default_factory=list)
    description: str | None = None
    collection: list[str] = Field(default_factory=list)
    embodiments: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)


class TrainingFact(Quote):
    model: str
    dataset: str
    role: str | None = None


class ResultFact(Quote):
    model: str
    value: float
    metric: str
    task: str | None = None
    benchmark: str | None = None
    suite: str | None = None
    embodiment: str | None = None
    perturbation: str | None = None
    trials: int | None = Field(default=None, ge=1)
    trials_reported: bool | None = None


class ChunkFacts(BaseModel):
    # Preserve compatibility with our existing tests.
    facts: list[Fact] = Field(default_factory=list)

    # New structured extraction outputs.
    models: list[ModelFact] = Field(default_factory=list)
    datasets: list[DatasetFact] = Field(default_factory=list)
    training: list[TrainingFact] = Field(default_factory=list)
    results: list[ResultFact] = Field(default_factory=list)
    paper_title: str | None = Field(
        default=None,
        description="Exact paper title as printed in the PDF, if visible on these pages",
    )


INSTRUCTIONS = """
You are extracting evidence-grounded information from research papers
about vision-language-action (VLA) robot models.

Read only the provided PDF pages.

Extract information into these categories:

1. models:
   Models described in the paper, including their names,
   aliases, descriptions, and model classes.

2. datasets:
   Datasets described in the paper, including their names,
   collection methods, embodiments, tasks, and modalities.

3. training:
   Explicit relationships between models and datasets,
   including the dataset's training role when reported.

4. results:
   Numerical experimental results, including the model,
   value, metric, benchmark, task, suite, embodiment,
   perturbation, and trial count when reported.

EVIDENCE RULES:
- Extract the paper's exact title when it appears on the provided pages.
- Do not invent or guess a paper title.
- Every extracted item must contain an exact quote from the PDF.
- Include the correct 1-indexed PDF page number.
- Use PDF lookup tools when evidence is uncertain or ambiguous.
- Do not repeatedly look up evidence that has already been verified.
- For numerical results in PDF tables, use find_value to verify the reported number on the cited page.
- Never invent missing information.
- Leave optional fields empty when unsupported.
- Do not confuse training datasets with evaluation benchmarks.
- Return empty lists when a category has no supported information.
- For datasets.collection, use only valid ontology collection-method labels.
- Assign a collection method only when supported by the cited PDF evidence.
- Do not guess collection methods from general dataset descriptions.
- If the collection method is unknown, leave collection empty.
"""
# yours to improve


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact | ModelFact | DatasetFact | TrainingFact | ResultFact]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, ChunkFacts]:
    """The chunk agent. Given the kDB root, it can also call find_quote, find_value, find_cell and check_pages
    from kdb-tools, so it can look a quote up before it answers instead of being sent back."""
    settings = dict(settings or {})
    settings.setdefault("max_tokens", 8192)
    agent = extraction_agent(model, ChunkFacts, INSTRUCTIONS, root=root, settings=settings)
    if root is not None:
        tools = KdbTools(root)

        @agent.output_validator
        def verify_result_values(ctx, out: ChunkFacts) -> ChunkFacts:
            problems = []

            for fact in out.results:
                value = str(fact.value)

                match = tools.find_value(
                    ctx.deps.document.stem,
                    fact.page,
                    value,
                )

                if not match.boxes:
                    problems.append(f"{fact.model}: value {value} was not found on PDF page {fact.page}.")

            if problems:
                raise ModelRetry(
                    "These numerical results could not be verified. "
                    "Correct them or remove them:\n" + "\n".join(problems)
                )

            return out

    return agent


def extract(
    agent: Agent[Chunk, ChunkFacts],
    pdf: Path,
    pages: list[int],
    prompt: str,
    context: int = 32768,
) -> ChunkFacts:
    hooks = Hooks()

    @hooks.on.before_model_request
    async def check_request_size(ctx, request_context):
        settings = request_context.model_settings or {}
        output_limit = int(settings.get("max_tokens", 8192))

        # Include conversation history, instructions, and tool schemas.
        request_text = repr(request_context.messages) + repr(request_context.model_request_parameters)

        guard.check(request_text, context)
        return request_context

    return agent.run_sync(
        prompt,
        deps=Chunk(pdf, pages),
        capabilities=[hooks],
    ).output


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def collect_chunk_facts(
    agent: Agent[Chunk, ChunkFacts],
    pdf: Path,
    context: int,
    pages_per_chunk: int = 3,
) -> ChunkFacts:
    """Collect all structured facts from every PDF chunk."""

    collected = ChunkFacts()

    for chunk, prompt in pdf_chunks(pdf, pages_per_chunk):
        # Reserve space for instructions and the model's response.
        guard.check(INSTRUCTIONS + "\n" + prompt, context - 2048)

        # Extract structured information from these pages.
        result = extract(agent, pdf, chunk.pages, prompt, context=context)

        # Preserve every category.
        collected.facts.extend(result.facts)
        collected.models.extend(result.models)
        collected.datasets.extend(result.datasets)
        collected.training.extend(result.training)
        collected.results.extend(result.results)

        if collected.paper_title is None and result.paper_title:
            collected.paper_title = result.paper_title.strip()

    return collected


def ingest(
    ctx: Context, pdf: Path, agent: Agent, context: int, pages_per_chunk: int = 3, origin: str | None = None
) -> Ingested:
    """Extract structured facts and write supported rows."""

    paper = register(ctx, pdf, origin)

    # Extract facts from every PDF chunk.
    extracted = collect_chunk_facts(
        agent,
        paper.pdf,
        context,
        pages_per_chunk,
    )

    # Combine supported fact types.
    facts = [
        *extracted.facts,
        *extracted.models,
        *extracted.datasets,
        *extracted.training,
        *extracted.results,
    ]

    # Save the paper's metadata when its title was extracted.
    rows = []

    if extracted.paper_title:
        rows.append(write_paper_row(ctx, paper, extracted.paper_title))

    # Save models, datasets, training relationships, and results.
    rows.extend(write_rows(ctx, paper, facts))

    return Ingested(
        paper,
        facts,
        rows,
        check(ctx, rows),
    )


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one.

    Name each row <table>/<iri>: that is the path of every finding on it."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


def locate_evidence(ctx: Context, paper: Paper, fact: Quote) -> dict:
    """Find the exact location of a fact's supporting quote in the PDF."""

    # Search the specified page for the exact quote.
    match = KdbTools(ctx.root).find_quote(
        paper.arxiv_id,
        fact.page,
        fact.quote,
    )

    if not match.boxes:
        raise ValueError(f"Quote not found on page {fact.page}: {fact.quote}")

    # Combine the matching text boxes into one bounding box.
    bbox = [
        min(box[0] for box in match.boxes),
        min(box[1] for box in match.boxes),
        max(box[2] for box in match.boxes),
        max(box[3] for box in match.boxes),
    ]

    return {
        "sha256": paper.sha256,
        "page": fact.page,
        "bbox": bbox,
        "quote": fact.quote,
    }


def annotate_facts(ctx: Context, paper: Paper, facts: list[Quote]) -> list[dict]:
    """Highlight verified quotes and register the annotated PDF."""

    if not facts:
        return []

    evidence = [locate_evidence(ctx, paper, fact) for fact in facts]

    marked = ctx.root / "annotated" / paper.pdf.name
    marked.parent.mkdir(parents=True, exist_ok=True)

    annotations = []
    for fact, ev in zip(facts, evidence):
        # Identify the subject of the extracted fact.
        label = (
            getattr(fact, "entity", None)
            or getattr(fact, "name", None)
            or getattr(fact, "model", None)
            or "research claim"
        )

        annotations.append(
            (
                fact.page,
                fact.quote,
                f"{type(fact).__name__}: {label}",
                ev["bbox"],
            )
        )

    results = highlight(paper.pdf, marked, annotations)

    if not all(results) or len(results) != len(annotations):
        raise ValueError("Some PDF highlights could not be created")

    RegisterMedia().submit(
        ctx,
        {
            "path": f"annotated/{paper.pdf.name}",
            "origin": "highlights by kdb ingest",
            "annotates": paper.sha256,
        },
    )

    return evidence


def write_paper_row(
    ctx: Context,
    paper: Paper,
    title: str,
    version: str | None = None,
) -> str:
    """Save a research paper to the papers table."""

    if not title.strip():
        raise ValueError("Paper title cannot be empty")

    iri = ctx.iri_base + "papers/" + paper.arxiv_id

    row = {
        "iri": iri,
        "title": title.strip(),
        "arxiv_id": paper.arxiv_id,
        "media": paper.sha256,
    }

    # Version is optional, but must be correct when provided.
    if version is not None:
        if not re.fullmatch(r"v[1-9]\d*", version):
            raise ValueError("Invalid arXiv version")
        row["version"] = version

    params = {
        "class_iri": "https://kdb.aegean.ai/vla/classes/paper",
        "rows": [row],
    }

    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)

    return f"papers/{iri}"



def resolve_ontology_iri(
    ontology_root: Path,
    folder: str,
    name: str,
) -> str:
    """Resolve an ontology term using its title, preferred label, or aliases."""

    directory = ontology_root / folder
    target = name.strip().casefold()

    for path in directory.glob("*.md"):
        labels = []
        iri = None
        reading_aliases = False

        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()

            if stripped == "---":
                if iri is not None:
                    break
                continue

            if reading_aliases and stripped.startswith("- "):
                labels.append(stripped[2:].strip("'\""))
                continue

            reading_aliases = False

            if ":" not in line or line.startswith(" "):
                continue

            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip().strip("'\"")

            if key in ("title", "pref_label"):
                labels.append(value)
            elif key == "iri":
                iri = value
            elif key == "alt_labels":
                reading_aliases = True

        if iri and any(label.casefold() == target for label in labels):
            return iri

    raise ValueError(f"Unknown ontology term '{name}' in {folder}")




def save_rows(
    ctx: Context,
    table: Literal["models", "datasets", "trained_on", "results"],
    rows: dict[str, dict],
) -> list[str]:
    """Preserve existing data and save rows to DuckLake."""

    if not rows:
        return []

    class_iris = {
        "models": "https://kdb.aegean.ai/vla/classes/model",
        "datasets": "https://kdb.aegean.ai/vla/classes/dataset",
        "trained_on": "https://kdb.aegean.ai/vla/classes/trained-on",
        "results": "https://kdb.aegean.ai/vla/classes/result",
    }

    if table not in class_iris:
        raise ValueError(f"Unsupported table: {table}")

    for iri, row in rows.items():
        # Retrieve information already stored for this entity.
        if table == "datasets":
            existing = ctx.lake.con.execute(
                "SELECT evidence, collection, aliases, description "
                "FROM datasets WHERE iri = ?",
                [iri],
            ).fetchone()
        else:
            existing = ctx.lake.con.execute(
                f"SELECT evidence FROM {table} WHERE iri = ?",
                [iri],
            ).fetchone()

        if existing is None:
            continue

        # Preserve evidence contributed by earlier papers.
        previous_evidence = existing[0] or []

        if isinstance(previous_evidence, str):
            previous_evidence = json.loads(previous_evidence)

        for ev in previous_evidence:
            if ev not in row["evidence"]:
                row["evidence"].append(ev)

        if table == "datasets":
            row.setdefault("collection", [])
            row.setdefault("aliases", [])

            # Preserve previously recorded collection methods.
            previous_collection = existing[1] or []

            if isinstance(previous_collection, str):
                previous_collection = json.loads(previous_collection)

            for method_iri in previous_collection:
                if method_iri not in row["collection"]:
                    row["collection"].append(method_iri)

            # Merge aliases without duplicates.
            previous_aliases = existing[2] or []

            if isinstance(previous_aliases, str):
                previous_aliases = json.loads(previous_aliases)

            known_names = {
                name.casefold()
                for name in [row["title"], *row["aliases"]]
            }

            for alias in previous_aliases:
                if alias.casefold() not in known_names:
                    row["aliases"].append(alias)
                    known_names.add(alias.casefold())

            # Preserve the existing description.
            previous_description = existing[3]

            if previous_description:
                row["description"] = previous_description

    # Write rows using the professor's required UpsertObjects action.
    params = {
        "class_iri": class_iris[table],
        "rows": list(rows.values()),
    }

    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)

    return [f"{table}/{iri}" for iri in rows]



def make_iri(ctx: Context, table: str, name: str) -> str:
    """Create a consistent IRI for a model or dataset."""

    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")

    if not slug:
        raise ValueError("Entity name cannot be empty")

    return ctx.iri_base + table + "/" + slug


def build_model_rows(
    ctx: Context,
    facts: list[tuple[Fact | ModelFact, dict]],
) -> dict[str, dict]:
    """Build model rows from facts and verified evidence."""

    models = {}

    for fact, ev in facts:
        name = (fact.name if isinstance(fact, ModelFact) else fact.entity).strip()

        iri = make_iri(ctx, "models", name)

        if iri not in models:
            models[iri] = {
                "iri": iri,
                "title": name,
                "evidence": [],
            }

        if ev not in models[iri]["evidence"]:
            models[iri]["evidence"].append(ev)

    return models



def build_dataset_rows(
    ctx: Context,
    facts: list[tuple[DatasetFact, dict]],
) -> dict[str, dict]:
    """Build dataset rows with metadata and verified evidence."""

    datasets = {}
    ontology_root = ctx.root / "ontology"

    for fact, ev in facts:
        name = fact.name.strip()
        iri = make_iri(ctx, "datasets", name)

        if iri not in datasets:
            datasets[iri] = {
                "iri": iri,
                "title": name,
                "aliases": [],
                "collection": [],
                "evidence": [],
            }

        row = datasets[iri]

        # Preserve alternative names without duplicates.
        for alias in fact.aliases:
            alias = alias.strip()
            if alias and alias.casefold() not in {
                value.casefold() for value in [name, *row["aliases"]]
            }:
                row["aliases"].append(alias)

        # Store a description when supported by the evidence.
        if fact.description and not row.get("description"):
            row["description"] = fact.description.strip()

        # Resolve collection methods to ontology Term IRIs.
        for method in fact.collection:
            method_iri = resolve_ontology_iri(
                ontology_root,
                "vla-datasets/collection",
                method,
            )

            if method_iri not in row["collection"]:
                row["collection"].append(method_iri)

        # Preserve supporting evidence.
        if ev not in row["evidence"]:
            row["evidence"].append(ev)

    return datasets



def build_training_rows(
    ctx: Context,
    facts: list[tuple[TrainingFact, dict]],
) -> dict[str, dict]:
    """Build model-dataset training relationships."""

    rows = {}

    for fact, evidence in facts:
        model = make_iri(ctx, "models", fact.model)
        dataset = make_iri(ctx, "datasets", fact.dataset)

        # Resolve the training role if one was reported.
        role = None
        if fact.role:
            for folder in ("datasets/roles", "vla-datasets/roles"):
                try:
                    role = resolve_ontology_iri(ctx.root / "ontology", folder, fact.role)
                    break
                except ValueError:
                    continue

            if role is None:
                raise ValueError(f"Unknown training role: {fact.role}")

        # Give each relationship a consistent identifier.
        model_id = model.rsplit("/", 1)[-1]
        dataset_id = dataset.rsplit("/", 1)[-1]
        role_id = role.rsplit("/", 1)[-1] if role else "unspecified"

        iri = ctx.iri_base + f"trained_on/{model_id}--{dataset_id}--{role_id}"

        if iri not in rows:
            rows[iri] = {
                "iri": iri,
                "model": model,
                "dataset": dataset,
                "evidence": [],
            }

            if role:
                rows[iri]["role"] = role

        if evidence not in rows[iri]["evidence"]:
            rows[iri]["evidence"].append(evidence)

    return rows


def build_result_rows(
    ctx: Context,
    facts: list[tuple[ResultFact, dict]],
) -> dict[str, dict]:
    """Build experimental result rows with verified evidence."""

    rows = {}

    folders = {
        "task": "robotics/tasks",
        "benchmark": "robotics/benchmarks",
        "suite": "robotics/benchmarks",
        "embodiment": "robotics/embodiments",
        "perturbation": "robotics/perturbations",
    }

    for fact, evidence in facts:
        model_iri = make_iri(ctx, "models", fact.model)

        # Distinguish results even when the same model
        # reports several measurements on one benchmark.
        identity = json.dumps(
            {"fact": fact.model_dump(), "sha256": evidence["sha256"]},
            sort_keys=True,
        )
        result_id = hashlib.sha256(identity.encode()).hexdigest()[:16]

        iri = make_iri(
            ctx,
            "results",
            f"{fact.model}-{fact.metric}-{result_id}",
        )

        title = f"{fact.model} - {fact.metric}"
        if fact.suite or fact.benchmark or fact.task:
            title += f" on {fact.suite or fact.benchmark or fact.task}"

        row = {
            "iri": iri,
            "title": title,
            "model": model_iri,
            "value": fact.value,
            "metric": fact.metric,
            "evidence": [evidence],
        }

        # Add only experimental conditions reported in the paper.
        for field, folder in folders.items():
            name = getattr(fact, field)

            if name:
                row[field] = resolve_ontology_iri(
                    ctx.root / "ontology",
                    folder,
                    name,
                )

        if fact.trials is not None:
            row["trials"] = fact.trials

        if fact.trials_reported is not None:
            row["trials_reported"] = fact.trials_reported

        if iri not in rows:
            rows[iri] = row
        elif evidence not in rows[iri]["evidence"]:
            rows[iri]["evidence"].append(evidence)

    return rows


def write_rows(
    ctx: Context,
    paper: Paper,
    facts: list[Fact | ModelFact | DatasetFact | TrainingFact | ResultFact],
) -> list[str]:
    """Convert extracted facts into verified database rows."""

    if not facts:
        return []

    # Reject unsupported fact types.
    for fact in facts:
        if isinstance(fact, (ModelFact, DatasetFact, TrainingFact, ResultFact)):
            continue

        if isinstance(fact, Fact) and fact.kind == "model":
            continue

        raise NotImplementedError(f"Unsupported fact type: {type(fact).__name__}")

    # Verify that every reported numerical result appears on its cited PDF page.
    tools = KdbTools(ctx.root)

    for fact in facts:
        if isinstance(fact, ResultFact):
            value = str(fact.value)

            match = tools.find_value(
                paper.arxiv_id,
                fact.page,
                value,
            )

            if not match.boxes:
                raise ValueError(f"Result value {value} was not found on PDF page {fact.page}")

    # Verify and highlight evidence once.
    evidence = annotate_facts(ctx, paper, facts)

    # Organize facts by type.
    model_facts = []
    dataset_facts = []
    training_facts = []
    result_facts = []

    for fact, ev in zip(facts, evidence):
        if isinstance(fact, ResultFact):
            result_facts.append((fact, ev))
        elif isinstance(fact, TrainingFact):
            training_facts.append((fact, ev))
        elif isinstance(fact, DatasetFact):
            dataset_facts.append((fact, ev))
        else:
            model_facts.append((fact, ev))

    # Build rows for each table.
    models = build_model_rows(ctx, model_facts)
    datasets = build_dataset_rows(ctx, dataset_facts)
    training = build_training_rows(ctx, training_facts)
    results = build_result_rows(ctx, result_facts)

    # Save all rows using the shared helper.
    written = []
    written.extend(save_rows(ctx, "models", models))
    written.extend(save_rows(ctx, "datasets", datasets))
    written.extend(save_rows(ctx, "trained_on", training))
    written.extend(save_rows(ctx, "results", results))

    return written
