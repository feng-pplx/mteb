#!/usr/bin/env python3
"""
Verification script for ToolSearchRetrieval evaluation

python run_tool_search_eval.py --model-type bm25
python run_tool_search_eval.py --model-name Qwen/Qwen3-Embedding-0.6B --trust-remote-code
"""

import argparse
import mteb

def main():
  parser = argparse.ArgumentParser(description="ToolSearch Retrieval Evaluation")
  parser.add_argument(
    "--model-type",
    type=str,
    default="local",
    choices=["local", "together", "bm25"],
    help="Model type: local (download model), together API, or bm25"
  )
  parser.add_argument(
    "--model-name",
    type=str,
    default="sentence-transformers/all-MiniLM-L6-v2",
    help="Model name or identifier (default: sentence-transformers/all-MiniLM-L6-v2)"
  )
  parser.add_argument(
    "--api-key",
    type=str,
    default=None,
    help="API key for remote inference services"
  )
  parser.add_argument(
    "--trust-remote-code",
    action="store_true",
    help="Trust remote code when loading models"
  )

  args = parser.parse_args()

  print("=== ToolSearch Evaluation Verification ===")
  print(f"Model Type: {args.model_type}")
  print(f"Model Name: {args.model_name}")
  print()

  # Load and inspect the task
  task = mteb.get_task('ToolSearchRetrieval')
  print(f"Task Name: {task.metadata.name}")
  print(f"Dataset: {task.metadata.dataset}")
  print(f"Eval splits: {task.metadata.eval_splits}")
  print(f"Main score: {task.metadata.main_score}")
  print()
   
  # Load the dataset to verify structure
  print("=== Dataset Verification ===")
  try:
    from datasets import load_dataset
     
    # Load all three configurations
    qrels = load_dataset('bowang0911/ToolSearch', split='test')
    corpus = load_dataset('bowang0911/ToolSearch', 'corpus', split='corpus') 
    queries = load_dataset('bowang0911/ToolSearch', 'queries', split='queries')
     
    print(f"Qrels (test): {len(qrels)} samples")
    print(f" Columns: {qrels.column_names}")
    print(f" First qrel: {qrels[0]}")
    print()
     
    print(f"Corpus: {len(corpus)} samples") 
    print(f" Columns: {corpus.column_names}")
    print(f" First doc: {corpus[0]}")
    print()
     
    print(f"Queries: {len(queries)} samples")
    print(f" Columns: {queries.column_names}")
    print(f" First query: {queries[0]}")
    print()
     
    # Check for 1:1 mapping
    qrel_query_ids = set(qrels['query-id'])
    qrel_corpus_ids = set(qrels['corpus-id'])
    query_ids = set(queries['_id'])
    corpus_ids = set(corpus['_id'])
     
    print("=== Dataset Consistency Check ===")
    print(f"Unique qrel query IDs: {len(qrel_query_ids)}")
    print(f"Unique qrel corpus IDs: {len(qrel_corpus_ids)}")
    print(f"Unique query IDs: {len(query_ids)}")
    print(f"Unique corpus IDs: {len(corpus_ids)}")
     
    print(f"All qrel queries in queries: {qrel_query_ids <= query_ids}")
    print(f"All qrel corpus in corpus: {qrel_corpus_ids <= corpus_ids}")
     
    # Check score distribution
    scores = qrels['score']
    unique_scores = set(scores)
    print(f"Unique relevance scores: {unique_scores}")
    print(f"Score distribution: {[(score, scores.count(score)) for score in unique_scores]}")
    print()
     
  except Exception as e:
    print(f"Error inspecting dataset: {e}")
    import traceback
    traceback.print_exc()
    return
   
  # Run embedding model evaluation with detailed logging
  print(f"=== Running {args.model_name if args.model_type != 'bm25' else 'BM25'} Evaluation ===")
  try:
    if args.model_type == "bm25":
      model = mteb.get_model("bm25s")
      print("Model: BM25")

    elif args.model_type == "local":
      from sentence_transformers import SentenceTransformer
      model = SentenceTransformer(args.model_name, trust_remote_code=args.trust_remote_code)
      print(f"Model: {model}")

    elif args.model_type == "together":
      from mteb.models.model_implementations.openai_models import OpenAIModel
      from openai import OpenAI
      if not args.api_key:
        raise ValueError("--api-key required for Together AI API")
      client = OpenAI(api_key=args.api_key, base_url="https://api.together.xyz/v1")
      model = OpenAIModel(model_name=args.model_name, max_tokens=8191, embed_dim=2560, client=client)
      print(f"Together AI Model: {args.model_name}")
     
    results = mteb.evaluate(model, task, cache=None)
    result = results[0]
     
    print(f"\nTask: {result.task_name}")
    print(f"Dataset revision: {result.dataset_revision}")
    print(f"Eval splits: {result.eval_splits}")
    print(f"Languages: {result.languages}")
     
    # Get detailed metrics
    test_metrics = result.scores['test'][0]
     
    print(f"\n=== Complete Results ===")
    print(f"Recall@1:  {test_metrics['recall_at_1']:.4f}")
    print(f"Recall@3:  {test_metrics['recall_at_3']:.4f}")
    print(f"Recall@5:  {test_metrics['recall_at_5']:.4f}")
    print(f"Recall@10: {test_metrics['recall_at_10']:.4f}")
    print(f"Recall@20: {test_metrics['recall_at_20']:.4f}")
    print(f"NDCG@1:   {test_metrics['ndcg_at_1']:.4f}")
    print(f"NDCG@10:  {test_metrics['ndcg_at_10']:.4f}")
    print(f"MAP@10:   {test_metrics['map_at_10']:.4f}")
    print(f"MRR@10:   {test_metrics['mrr_at_10']:.4f}")
    print(f"Accuracy:  {test_metrics['accuracy']:.4f}")

    # Summary
    print(f"\n=== Summary ===")
    print(f"Main Score (NDCG@10): {test_metrics['ndcg_at_10']:.4f}")
    print(f"Recall@10: {test_metrics['recall_at_10']:.1%}")
       
  except Exception as e:
    print(f":x: Error during evaluation: {e}")
    import traceback
    traceback.print_exc()

if __name__ == "__main__":
  main()