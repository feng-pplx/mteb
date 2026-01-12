from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ToolSearchRetrieval(AbsTaskRetrieval):
  metadata = TaskMetadata(
    name="ToolSearchRetrieval",
    description=(
      "A tool retrieval benchmark for evaluating embedding models on matching user prompts to relevant programming tools. "
      "Contains 580 programming tools with their descriptions and corresponding natural language prompts."
    ),
    reference="https://huggingface.co/datasets/bowang0911/ToolSearch",
    dataset={
      "path": "bowang0911/ToolSearch",
      "revision": "main",
    },
    type="Retrieval",
    category="t2t",
    modalities=["text"],
    eval_splits=["test"],
    eval_langs=["eng-Latn"],
    main_score="ndcg_at_10",
    date=["2025-01-01", "2025-01-01"], # dataset creation date
    domains=["Programming", "Engineering", "Written"],
    task_subtypes=["Code retrieval"],
    license="mit",
    annotations_creators="human-annotated",
    dialect=[],
    sample_creation="created",
    bibtex_citation=r"""
@dataset{toolsearch2025,
 title={ToolSearch: A Tool Retrieval Dataset for Embedding Evaluation},
 author={Bo Wang},
 year={2025},
 publisher={Hugging Face},
 url={https://huggingface.co/datasets/bowang0911/ToolSearch}
}
""",
    prompt={
      "query": "Given a user request for a programming tool, retrieve the most relevant tool from the available options"
    },
  )