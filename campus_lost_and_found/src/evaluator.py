
"""Module 6: Evaluation and five-mode ablation study

Implements the metrics and modes in the Symbolic-Lexical Campus Lost and
Found Matcher project specification. Uses only Python's standard library.

Design choices where the PDF permits alternatives:
* Exact Lookup (Mode 1): literal equality of preprocessed token sets.
* Trace Accuracy: exact SET equality for fired vs. expected rule IDs.
* Every mode uses deterministic score-descending, found-ID-ascending sorting.
"""

from typing import Dict, List, Set, Tuple

from .inference import forward_chain, initialize_working_memory
from .models import ProcessedReport, Report, Rule
from .preprocessor import preprocess_text
from .ranker import rank_candidates, weighted_jaccard


# Type aliases make the function signatures easier to read.
# A ranking contains found report IDs paired with their similarity scores.
Ranking = List[Tuple[str, float]]

# Each lost report maps to its correct found report and expected rule IDs.
GroundTruth = Dict[str, Tuple[str, Set[str]]]


# Names of the five experimental configurations in the ablation study.
MODE_NAMES = (
    "Mode 1 - Exact Lookup",
    "Mode 2 - Raw Jaccard",
    "Mode 3 - Pruning + Raw Jaccard",
    "Mode 4 - Pruning + Inference + Uniform Weights",
    "Mode 5 - Full System",
)


def compute_retrieval_metrics(
    rankings: Dict[str, Ranking], ground_truth: GroundTruth
) -> Dict[str, float]:
    """Evaluate Top-1, Top-3 and MRR over ALL labeled lost report IDs.

    A true found ID counts as a hit only if its similarity score is > 0.
    A missing query, missing answer or score-zero answer contributes zero.
    Returns zero metrics when no ground truth queries are supplied.
    """

    # Avoid division by zero when the evaluation set is empty.
    if not ground_truth:
        return {"Top-1 Accuracy": 0.0, "Top-3 Accuracy": 0.0, "MRR": 0.0}

    top1 = 0
    top3 = 0
    reciprocal_rank_sum = 0.0

    # Evaluate every lost report that has a verified ground-truth match.
    for lost_id, (true_found_id, _) in ground_truth.items():

        # If a query has no ranking, it contributes zero to all metrics.
        candidate_list = rankings.get(lost_id, [])

        # Rankings use 1-based positions, as required by retrieval metrics.
        for rank, (found_id, score) in enumerate(candidate_list, start=1):

            # A correct item with a zero score is not considered retrieved.
            if found_id == true_found_id and score > 0.0:

                # Top-1 is correct only when the answer is ranked first.
                if rank == 1:
                    top1 += 1

                # Top-3 is correct when the answer appears in positions 1–3.
                if rank <= 3:
                    top3 += 1

                # MRR rewards correct answers that appear higher in the ranking.
                reciprocal_rank_sum += 1.0 / rank

                # Each query has only one correct found report.
                break

    # Use the total number of labeled queries as the denominator.
    n = len(ground_truth)

    return {
        "Top-1 Accuracy": top1 / n,
        "Top-3 Accuracy": top3 / n,
        "MRR": reciprocal_rank_sum / n,
    }


def compute_trace_accuracy(
    processed_reports: Dict[str, ProcessedReport], ground_truth: GroundTruth
) -> float:
    """Fraction of labeled queries with EXACTLY the expected fired rule IDs.

    We compare sets, not firing order. Missing processed report IDs count as
    incorrect. When both rule sets are empty, this correctly counts as exact.
    """

    # Return zero when there are no labeled queries to evaluate.
    if not ground_truth:
        return 0.0

    exact_matches = 0

    # Compare the inferred rule trace with the expected rules for each query.
    for lost_id, (_, expected_rules) in ground_truth.items():

        # Retrieve the processed report produced by the corresponding mode.
        processed = processed_reports.get(lost_id)

        # Set equality checks that the same rules fired, regardless of order.
        if processed is not None and set(processed.trace) == expected_rules:
            exact_matches += 1

    # Calculate the fraction of queries with an exact rule-set match.
    return exact_matches / len(ground_truth)


def _passes_basic_constraints(lost: Report, found: Report) -> bool:
    """Mode 3 ONLY: prune on date and domain (NOT concepts or colors)."""

    # Reject a found report dated before the item was lost.
    if found.date < lost.date:
        return False

    # Reject different known domains, but allow unknown domains.
    if (
        lost.domain != "unknown"
        and found.domain != "unknown"
        and lost.domain != found.domain
    ):
        return False

    # The candidate passes the temporal and domain constraints.
    return True


def _sorted_candidates(candidates: Ranking) -> Ranking:
    """Sort by similarity descending, then found report ID ascending."""

    # Negative score gives descending order; ID provides deterministic ties.
    return sorted(candidates, key=lambda item: (-item[1], item[0]))


def _check_ids(
    lost_reports: List[Report], found_reports: List[Report], ground_truth: GroundTruth
) -> None:
    """Reject a silently invalid benchmark; unlabeled lost reports are allowed."""

    # Collect report IDs to check for duplicates and invalid references.
    lost_ids = [r.id for r in lost_reports]
    found_ids = [r.id for r in found_reports]

    # Duplicate IDs could make a query or candidate ambiguous.
    if len(lost_ids) != len(set(lost_ids)) or len(found_ids) != len(set(found_ids)):
        raise ValueError("Report IDs must be unique within lost and found collections")

    # Every ground-truth lost ID must exist in the lost reports.
    unknown_lost = set(ground_truth) - set(lost_ids)
    if unknown_lost:
        raise ValueError(f"Ground truth refers to missing lost IDs: {sorted(unknown_lost)}")

    # Every correct found ID must exist in the found reports.
    unknown_found = {target for target, _ in ground_truth.values()} - set(found_ids)
    if unknown_found:
        raise ValueError(f"Ground truth refers to missing found IDs: {sorted(unknown_found)}")


def run_ablation_study(
    lost_reports: List[Report],
    found_reports: List[Report],
    rules: List[Rule],
    stopwords: Set[str],
    ground_truth: GroundTruth,
) -> Dict[str, Dict[str, float]]:
    """Run the five prescribed modes independently and return their metrics.

    Mode 1: Exact preprocessed TOKEN-SET equality, no inference/pruning.
    Mode 2: Raw-token unweighted Jaccard, no inference/pruning.
    Mode 3: Mode 2 with ONLY temporal/domain pruning.
    Mode 4: Forward chaining + all 4 constraints + uniform fact weights.
    Mode 5: Forward chaining + all 4 constraints + weighted fact Jaccard.

    All ProcessedReport objects are freshly initialized for each mode, so
    forward chaining never mutates caller-owned objects or another mode.
    Queries without a ground-truth label are not included in evaluation.
    """

    # Validate report IDs and ground-truth references before running experiments.
    _check_ids(lost_reports, found_reports, ground_truth)

    # Create a lookup so each ground-truth lost ID can retrieve its report.
    report_by_id = {report.id: report for report in lost_reports}

    # Only labeled lost reports are used as evaluation queries.
    query_reports = [report_by_id[lost_id] for lost_id in ground_truth]

    # Store the metrics for each ablation configuration.
    result: Dict[str, Dict[str, float]] = {}

    # Run each of the five experimental configurations separately.
    for mode_number, mode_name in enumerate(MODE_NAMES, start=1):

        # Rankings and processed reports are reset for every mode.
        rankings: Dict[str, Ranking] = {}
        processed_queries: Dict[str, ProcessedReport] = {}

        if mode_number <= 3:

            # Modes 1–3 use raw lexical tokens without symbolic inference.
            # Preprocess each report once to avoid repeated processing.
            tokenized_lost = {
                report.id: preprocess_text(report.text, stopwords)
                for report in query_reports
            }

            tokenized_found = {
                report.id: preprocess_text(report.text, stopwords)
                for report in found_reports
            }

            # Generate rankings for every labeled lost report.
            for lost in query_reports:
                lost_tokens = tokenized_lost[lost.id]
                candidates: Ranking = []

                # Compare the lost report against each found report.
                for found in found_reports:

                    # Mode 3 applies only temporal and domain constraints.
                    if mode_number == 3 and not _passes_basic_constraints(lost, found):
                        continue

                    found_tokens = tokenized_found[found.id]

                    if mode_number == 1:

                        # Exact Lookup assigns 1 only when token sets are identical.
                        score = 1.0 if lost_tokens == found_tokens else 0.0

                    else:

                        # Modes 2 and 3 use unweighted Jaccard over raw tokens.
                        # Facts are represented as ("token", token) pairs.
                        a = {("token", token) for token in lost_tokens}
                        b = {("token", token) for token in found_tokens}

                        score = weighted_jaccard(a, b, uniform=True)

                    # Keep the candidate and its calculated similarity score.
                    candidates.append((found.id, score))

                # Sort candidates consistently before storing the ranking.
                rankings[lost.id] = _sorted_candidates(candidates)

                # Store a token-only processed report for trace evaluation.
                # No rules are fired in Modes 1–3.
                processed_queries[lost.id] = ProcessedReport(
                    report=lost,
                    tokens=set(lost_tokens),
                    facts={("token", token) for token in lost_tokens},
                    trace=[],
                )

        else:

            # Modes 4 and 5 use forward chaining and all compatibility rules.
            # Create fresh processed found reports for this mode.
            found_pool = [
                forward_chain(
                    initialize_working_memory(report, stopwords),
                    rules
                )
                for report in found_reports
            ]

            # Process each labeled lost report and rank its found candidates.
            for lost in query_reports:

                # Initialize working memory and apply the inference rules.
                proc_lost = forward_chain(
                    initialize_working_memory(lost, stopwords),
                    rules
                )

                # Save the inferred report for trace-accuracy evaluation.
                processed_queries[lost.id] = proc_lost

                # Mode 4 uses uniform weights; Mode 5 uses feature weights.
                rankings[lost.id] = rank_candidates(
                    proc_lost,
                    found_pool,
                    use_pruning=True,
                    uniform_weights=(mode_number == 4),
                )

        # Calculate retrieval metrics for the current ablation mode.
        metrics = compute_retrieval_metrics(rankings, ground_truth)

        # Calculate rule-trace accuracy for the current mode.
        metrics["Trace Accuracy"] = compute_trace_accuracy(
            processed_queries, ground_truth
        )

        # Store the results under the corresponding mode name.
        result[mode_name] = metrics

    # Return the metrics for all five configurations.
    return result

