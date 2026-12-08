
# IVF Vector Index from Scratch

A lightweight Approximate Nearest Neighbor (ANN) search engine built using Python and NumPy.

This project implements an Inverted File (IVF-Flat) index using K-Means clustering and cosine similarity to search dense vector embeddings.

## Overview

Traditional exhaustive vector search compares a query against every vector in a dataset. This project explores how clustering can reduce the number of comparisons required during search.

The implementation divides vectors into clusters using K-Means and searches only selected clusters during querying.

### How It Works

1. **Training:** Selects initial centroids from the dataset.
2. **Clustering:** Uses iterative K-Means updates to calculate cluster centroids.
3. **Indexing:** Assigns vectors to their nearest centroid.
4. **Searching:** Searches selected clusters using cosine similarity.
5. **Persistence:** Saves and loads the trained index using Python pickle.

## Features

- Vector normalization using NumPy.
- K-Means-based clustering.
- Inverted file indexing.
- Approximate nearest neighbor search.
- Cosine similarity scoring.
- Configurable number of clusters and search probes.
- Index serialization and loading.
- Input validation for vector dimensions and ID counts.
- Automated unit tests using pytest.

## Technologies Used

- Python
- NumPy
- pytest
- Git and GitHub

## Project Structure

```text
vector-index-numpy/
├── ivf_index.py
├── benchmark.py
├── README.md
├── LICENSE
└── tests/
    └── test_index.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/MokshaC05/vector-index-numpy.git
cd vector-index-numpy
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install numpy pytest
```

## Usage

```python
import numpy as np
from ivf_index import IVFVectorIndex

dimension = 8
vectors = np.random.randn(100, dimension)
ids = [f"doc_{i}" for i in range(100)]

index = IVFVectorIndex(dimension=dimension, n_clusters=5)
index.train_and_build(ids, vectors)

query_vector = np.random.randn(dimension)
results = index.query(query_vector, top_k=3, n_probe=2)

print(results)
```

## Running Tests

Run the test suite:

```bash
python -m pytest -v
```

### Test Coverage

- Query before training
- Insufficient training samples
- Exact-match retrieval
- Serialization and persistence
- Mismatched IDs and vectors
- Incorrect vector dimensions

**Current test status:** 6 tests passing.

## Future Improvements

- Add more edge-case unit tests.
- Improve input validation and error handling.
- Benchmark against brute-force search.
- Evaluate recall and query latency.
- Explore alternative clustering strategies.

## Learning Objectives

This project explores:

- Vector embeddings
- Cosine similarity
- K-Means clustering
- Approximate nearest neighbor search
- NumPy vectorization
- Unit testing and software validation

## License

See the LICENSE file for license information.
