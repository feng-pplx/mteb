from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class CustomToolSearchRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CustomToolSearchRetrieval",
        description=(
            "A custom tool retrieval benchmark for evaluating embedding models on matching user prompts to MCP programming tools. "
            "Contains tools with descriptions and parameter information with corresponding natural language prompts."
        ),
        reference="https://github.com/embeddings-benchmark/mteb",
        dataset={
            "path": "custom_tool_search_data",  # Local directory
            "revision": "local",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=["2025-01-01", "2025-01-09"],
        domains=["Programming", "Engineering", "Written"],
        task_subtypes=["Code retrieval"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation="",
        prompt={
            "query": "Given a user request for a programming tool, retrieve the most relevant tool from the available options"
        },
    )

    def load_data(self, **kwargs):
        """Load data from local JSONL files"""
        import json
        from pathlib import Path
        from datasets import Dataset

        data_dir = Path("/traindata/datasets/tool_retrieval/retrieval_model_eval/20260112/mteb_dataset")

        if not data_dir.exists():
            raise FileNotFoundError(
                f"Custom dataset not found at {data_dir}. "
                f"Please run convert_custom_dataset.py first."
            )

        # Load corpus
        corpus = []
        with open(data_dir / "corpus.jsonl", "r") as f:
            for line in f:
                corpus.append(json.loads(line))

        # Load queries
        queries = []
        with open(data_dir / "queries.jsonl", "r") as f:
            for line in f:
                queries.append(json.loads(line))

        # Load qrels and convert to dict format
        qrels_dict = {}
        with open(data_dir / "qrels.jsonl", "r") as f:
            for line in f:
                qrel = json.loads(line)
                query_id = qrel['query-id']
                corpus_id = qrel['corpus-id']
                score = qrel['score']

                if query_id not in qrels_dict:
                    qrels_dict[query_id] = {}
                qrels_dict[query_id][corpus_id] = int(score)

        # Convert to datasets and rename _id to id
        corpus_dataset = Dataset.from_list(corpus).rename_column("_id", "id")
        queries_dataset = Dataset.from_list(queries).rename_column("_id", "id")

        # Format for MTEB
        self.corpus = {"test": corpus_dataset}
        self.queries = {"test": queries_dataset}
        self.relevant_docs = {"test": qrels_dict}
