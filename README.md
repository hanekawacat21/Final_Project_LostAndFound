# Campus Lost-and-Found Matching System

A prototype system that matches lost-item reports with found-item reports using text preprocessing, knowledge representation, rule-based inference, compatibility filtering, and weighted Jaccard similarity.

Live site: https://bardoquillomalupangue170.streamlit.app

## Project Overview

This project aims to help identify possible matches between lost and found items on campus. Since users may describe the same item using different words or details, the system uses symbolic reasoning and text similarity to rank potential matches.

The system applies two main AI techniques:

- **Knowledge Representation:** Converts report descriptions into predicate-value facts.
- **Expert Systems:** Uses forward-chaining rules to infer additional information from known facts.

Text preprocessing and weighted similarity support the matching process.

## Features

- Text preprocessing through lowercasing, punctuation removal, stopword removal, and bigram extraction.
- Predicate-value fact representation.
- Forward-chaining inference using 30 manually defined rules.
- Compatibility filtering based on date, domain, concept, and color.
- Candidate ranking using weighted Jaccard similarity.
- Five evaluation configurations for comparing system performance.
- Evaluation metrics including Top-1 accuracy, Top-3 accuracy, and Mean Reciprocal Rank (MRR).

## Project Structure

```text
project/
│
├── data/
│   ├── reports.csv
│   ├── ground_truth.csv
│   ├── rules.json
│   └── stopwords.txt
│
├── src/
│   ├── main.py
│   ├── models.py
│   ├── loader.py
│   ├── preprocessor.py
│   ├── inference.py
│   ├── ranker.py
│   └── evaluator.py
│
└── README.md
```

## Requirements

- Python 3.10 or later
- No external Python packages required. The implementation uses Python's standard library.

## How to Run

1. Clone the repository:

   ```bash
   git clone <repository-url>
   ```

2. Navigate to the project directory:

   ```bash
   cd <repository-folder>
   ```

3. Run the evaluation:

   ```bash
   python src/main.py
   ```

The program loads the reports, rules, stopwords, and ground-truth data, then runs the five evaluation configurations and displays their results.

## Evaluation Modes

The system compares five configurations:

| Mode | Description |
|---|---|
| Mode 1 | Exact Lookup |
| Mode 2 | Raw Jaccard Similarity |
| Mode 3 | Date and Domain Pruning with Raw Jaccard |
| Mode 4 | Pruning, Inference, and Uniform Weights |
| Mode 5 | Full System with Weighted Jaccard |

The evaluation uses the following metrics:

- **Top-1 Accuracy:** Measures how often the correct match is ranked first.
- **Top-3 Accuracy:** Measures how often the correct match appears among the first three results.
- **MRR:** Measures how highly the correct match is ranked.
- **Trace Accuracy:** Measures whether the fired inference rules match the expected rule sets.

## Dataset

The project uses a manually constructed dataset based on item descriptions provided by classmates.

| Data | Count |
|---|---:|
| Lost-item reports | 14 |
| Found-item reports | 25 |
| Labeled matching queries | 12 |
| Inference rules | 30 |

The dataset is intended for prototype testing and is not a representative sample of all campus lost-and-found reports.

## Results

The full system achieved the following results:

| Metric | Result |
|---|---:|
| Top-1 Accuracy | 0.833 |
| Top-3 Accuracy | 0.833 |
| MRR | 0.833 |
| Trace Accuracy | 1.000 |

The full system correctly ranked 10 out of 12 labeled matches first. It performed better than the raw Jaccard baseline in Top-1 accuracy and MRR, although its Top-3 accuracy was lower.

## Limitations

- The dataset is small and manually constructed.
- The inference rules and feature weights are manually defined.
- Strict compatibility constraints may reject correct matches when report details or categories differ.
- The system does not automatically learn new rules or feature weights.
- Suggested matches require human verification before an item is returned.

## Authors

- Carl Cyrill Malupangue
- Kyle Schel Bardoquillo

**Course:** DS170: Introduction to Artificial Intelligence  
**University:** University of the Philippines Mindanao
