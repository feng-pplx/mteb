# ToolSearch Retrieval Task - Development Context

## Overview
Added a new retrieval task called **ToolSearchRetrieval** to MTEB for evaluating embedding models on matching user prompts to programming tools.

## Dataset
- **Name**: ToolSearch
- **HuggingFace Path**: `bowang0911/ToolSearch`
- **Size**: 580 programming tools with descriptions and natural language prompts
- **Task Type**: Text-to-text retrieval (English)
- **Main Metric**: NDCG@10

## Files Created/Modified

### 1. Task Definition
**File**: `mteb/tasks/retrieval/multilingual/tool_search_retrieval.py`
- Defines `ToolSearchRetrieval` class
- Inherits from `AbsTaskRetrieval`
- Metadata includes:
  - Dataset path: `bowang0911/ToolSearch`
  - Languages: English (eng-Latn)
  - Main score: NDCG@10
  - Domains: Programming, Engineering, Code retrieval
  - License: MIT

### 2. Task Registration
**File**: `mteb/tasks/retrieval/multilingual/__init__.py`
- Added import: `from .tool_search_retrieval import ToolSearchRetrieval`
- Added to `__all__` list: `"ToolSearchRetrieval"`

### 3. Evaluation Script
**File**: `run_tool_search_eval.py`
- Comprehensive evaluation script with dataset verification
- Supports multiple model types via command-line arguments

## Evaluation Script Usage

```bash
# BM25 baseline
python run_tool_search_eval.py --model-type bm25

# Local embedding models
python run_tool_search_eval.py --model-name sentence-transformers/all-MiniLM-L6-v2
python run_tool_search_eval.py --model-name Qwen/Qwen3-Embedding-0.6B --trust-remote-code

# Together AI API (requires valid API key)
python run_tool_search_eval.py --model-type together --model-name Qwen/Qwen3-Embedding-4B --api-key YOUR_KEY
```

### Command-line Arguments
- `--model-type`: Choose from `local`, `together`, or `bm25` (default: `local`)
- `--model-name`: Model identifier (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `--api-key`: API key for Together AI service
- `--trust-remote-code`: Flag for models requiring remote code execution

## Evaluation Results (Baseline)

### BM25 Performance
- **NDCG@10**: 0.6385
- **Recall@10**: 81.6%
- **Recall@1**: 46.6%
- **MRR@10**: 0.5826
- **MAP@10**: 0.5819
- **Accuracy**: 46.6%

### sentence-transformers/all-MiniLM-L6-v2 Performance
- **NDCG@10**: 0.6863
- **Recall@10**: 85.5%
- **Recall@1**: 50.7%
- **MRR@10**: 0.6315
- **MAP@10**: 0.6315
- **Accuracy**: 50.7%

## Dataset Structure

### Splits
- `test`: 580 query-document pairs (qrels)
- `corpus`: 580 tool documents
- `queries`: 580 natural language queries

### Data Format
**Qrels**:
```python
{'query-id': 'q_0', 'corpus-id': '0', 'score': 1.0}
```

**Corpus**:
```python
{'_id': '0', 'title': 'github.list_notifications', 'text': 'github.list_notifications: List notifications'}
```

**Queries**:
```python
{'_id': 'q_0', 'text': 'Show me all my recent GitHub notifications'}
```

### Data Characteristics
- 1:1 mapping between queries and corpus documents
- All relevance scores are 1.0 (binary relevance)
- 580 unique query IDs
- 580 unique corpus IDs

## Dependencies

### Required Packages
```bash
pip install mteb sentence-transformers
pip install bm25s PyStemmer  # For BM25
pip install tiktoken  # For OpenAI-compatible API models
```

## Known Issues

### NumPy Compatibility Warnings
- NumPy 2.x incompatibility with numexpr/bottleneck
- Non-critical warnings that don't affect evaluation results
- Can be resolved by downgrading to numpy<2 if needed

### Together AI API
- Requires valid API key from https://api.together.ai/settings/api-keys
- Embedding dimension: 2560 for Qwen3-Embedding models
- Max tokens: 8191

## Git Status
```
M  mteb/tasks/retrieval/multilingual/__init__.py
?? mteb/tasks/retrieval/multilingual/tool_search_retrieval.py
?? run_tool_search_eval.py
```

## Next Steps

### Potential Improvements
1. Test with more embedding models (Qwen3-Embedding-0.6B, Qwen3-Embedding-4B, etc.)
2. Add support for other API providers if needed
3. Create proper MTEB task submission for official benchmark inclusion
4. Add caching support for repeated evaluations
5. Consider adding validation split if available

### Evaluation TODO
- [ ] Run Qwen3-Embedding-0.6B locally (smaller model, ~600MB)
- [ ] Run Qwen3-Embedding-4B via Together AI (with valid API key)
- [ ] Compare results with other code/tool retrieval benchmarks
- [ ] Document model comparison table
- [ ] Submit task to MTEB repository (if desired)

## Contact & Authentication
- HuggingFace: Logged in as `fenglidaniel`
- Together AI: Need valid API key for remote evaluation

## Repository
- **Location**: `/Users/fing.li/repos/github.com/embeddings-benchmark/mteb`
- **Branch**: main
- **Remote**: origin/main (up to date)
