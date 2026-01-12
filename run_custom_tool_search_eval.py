#!/usr/bin/env python3
"""
Evaluation script for CustomToolSearchRetrieval task
"""

import argparse
import mteb

def main():
  parser = argparse.ArgumentParser(description="Custom ToolSearch Retrieval Evaluation")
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
    help="API key for Together AI service"
  )
  parser.add_argument(
    "--trust-remote-code",
    action="store_true",
    help="Trust remote code when loading models"
  )

  args = parser.parse_args()

  print("=== Custom ToolSearch Evaluation ===")
  print(f"Model Type: {args.model_type}")
  print(f"Model Name: {args.model_name}")
  print()

  # Load task
  task = mteb.get_task('CustomToolSearchRetrieval')
  print(f"Task Name: {task.metadata.name}")
  print(f"Eval splits: {task.metadata.eval_splits}")
  print(f"Main score: {task.metadata.main_score}")
  print()

  # Run evaluation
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
    return

if __name__ == "__main__":
  main()
