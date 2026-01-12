#!/usr/bin/env python3
"""
Convert custom MCP tools dataset (YAML corpus + CSV queries) to MTEB format
"""

import yaml
import pandas as pd
import json
import fire
from pathlib import Path
from collections import defaultdict

def format_input_schema(input_schema):
    """Format input_schema into readable text with parameter descriptions"""
    if not input_schema or not isinstance(input_schema, dict):
        return ""

    properties = input_schema.get('properties', {})
    if not properties:
        return ""

    # Extract parameter descriptions
    param_descriptions = []

    def extract_params(props, prefix=""):
        """Recursively extract parameter descriptions"""
        for param_name, param_info in props.items():
            if isinstance(param_info, dict):
                # Get description
                desc = param_info.get('description', '')
                param_type = param_info.get('type', '')

                # Handle nested input objects
                if 'properties' in param_info:
                    extract_params(param_info['properties'], prefix=f"{param_name}.")
                elif desc:
                    full_name = f"{prefix}{param_name}" if prefix else param_name
                    if param_type:
                        param_descriptions.append(f"{full_name} ({param_type}): {desc}")
                    else:
                        param_descriptions.append(f"{full_name}: {desc}")

    extract_params(properties)

    if param_descriptions:
        return "Parameters:\n" + "\n".join(f"- {pd}" for pd in param_descriptions)
    return ""

def load_yaml_corpus(yaml_path):
    """Load multi-document YAML file with MCP tools"""
    corpus = []
    with open(yaml_path, 'r') as f:
        # Load all YAML documents
        docs = list(yaml.safe_load_all(f))

    for idx, doc in enumerate(docs):
        if doc is None:
            continue

        # Extract tool information
        tool_id = str(idx)
        name = doc.get('name', f'tool_{idx}')
        description = doc.get('description', '')
        input_schema = doc.get('input_schema', {})

        # Format parameter descriptions
        params_text = format_input_schema(input_schema)

        # Build comprehensive text representation
        text_parts = [f"{name}: {description}" if description else name]
        if params_text:
            text_parts.append(params_text)

        text = "\n".join(text_parts)

        # Create corpus entry
        corpus.append({
            '_id': tool_id,
            'title': name,
            'text': text
        })

    print(f"Loaded {len(corpus)} tools from corpus")
    return corpus, {doc['name']: str(idx) for idx, doc in enumerate(docs) if doc and 'name' in doc}

def load_csv_queries(csv_path, tool_name_to_id):
    """Load queries from CSV with tool labels"""
    df = pd.read_csv(csv_path)

    print(f"Loaded {len(df)} rows from CSV")
    print(f"Columns: {df.columns.tolist()}")

    queries = []
    qrels = []

    # Track query ID counter and tool matching stats
    query_counter = 0
    matched = 0
    unmatched = 0
    unmatched_tools = defaultdict(int)

    for idx, row in df.iterrows():
        query_text = row['query_string']
        tool_name = row['tool_name']

        # Map tool name to corpus ID
        if tool_name in tool_name_to_id:
            corpus_id = tool_name_to_id[tool_name]
            matched += 1
        else:
            # Tool not found in corpus, skip this query
            unmatched += 1
            unmatched_tools[tool_name] += 1
            continue

        query_id = f"q_{query_counter}"
        query_counter += 1

        # Add query
        queries.append({
            '_id': query_id,
            'text': query_text
        })

        # Add qrel (relevance judgment)
        qrels.append({
            'query-id': query_id,
            'corpus-id': corpus_id,
            'score': 1.0  # Binary relevance
        })

    print(f"\nMatching statistics:")
    print(f"  Matched queries: {matched}")
    print(f"  Unmatched queries: {unmatched}")

    if unmatched > 0:
        print(f"\nTop 10 unmatched tools:")
        for tool, count in sorted(unmatched_tools.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {tool}: {count} queries")

    return queries, qrels

def save_jsonl(data, output_path):
    """Save data as JSONL format"""
    with open(output_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    print(f"Saved {len(data)} items to {output_path}")

def main(
    corpus_yaml: str = "/traindata/datasets/tool_retrieval/retrieval_model_eval/20260112/mcp_tools.yaml",
    queries_csv: str = "/traindata/datasets/tool_retrieval/retrieval_model_eval/20260112/sampled_mcp_calls.csv",
    output_dir: str = "/traindata/datasets/tool_retrieval/retrieval_model_eval/20260112/mteb_dataset/"
):

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(exist_ok=True)
    print("=== Converting Custom Dataset to MTEB Format ===\n")

    # Load corpus
    print("Loading corpus...")
    corpus, tool_name_to_id = load_yaml_corpus(Path(corpus_yaml))

    # Load queries and create qrels
    print("\nLoading queries and creating qrels...")
    queries, qrels = load_csv_queries(Path(queries_csv), tool_name_to_id)

    # Save outputs
    print("\nSaving outputs...")
    save_jsonl(corpus, output_dir_path / "corpus.jsonl")
    save_jsonl(queries, output_dir_path / "queries.jsonl")
    save_jsonl(qrels, output_dir_path / "qrels.jsonl")

    # Print summary statistics
    print("\n=== Summary ===")
    print(f"Corpus size: {len(corpus)} tools")
    print(f"Queries: {len(queries)}")
    print(f"Qrels: {len(qrels)}")
    print(f"Output directory: {output_dir_path.absolute()}")

    # Coverage statistics
    used_corpus_ids = set(qrel['corpus-id'] for qrel in qrels)
    print(f"\nCorpus coverage: {len(used_corpus_ids)}/{len(corpus)} tools have queries ({len(used_corpus_ids)/len(corpus)*100:.1f}%)")

if __name__ == "__main__":
    fire.Fire(main)
