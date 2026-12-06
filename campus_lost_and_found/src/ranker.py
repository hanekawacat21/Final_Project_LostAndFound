"""Stage 2: feature-weighted Jaccard ranking for lost-and-found reports.

Module 5 from our Symbolic-Lexical Campus Lost and Found Matcher
specification. This module accepts Processed Report objects from Module 4.
"""

from typing import List, Set, Tuple

from .inference import is_compatible
from .models import Fact, ProcessedReport


def get_feature_weight(fact: Fact, uniform: bool = False) -> float:
    """Return the weight assigned to a feature according to its predicate."""
    if uniform:
        return 1.0

    predicate = fact[0]

    # Concepts receive the highest weight due to their semantic importance.
    if predicate == "concept":
        return 3.0

    # Descriptive attributes and location receive intermediate weights.
    if predicate in {"subtype", "material", "color", "brand", "zone"}:
        return 2.0

    # Tokens and unspecified predicates receive the default weight.
    return 1.0


def weighted_jaccard(
    facts_a: Set[Fact],
    facts_b: Set[Fact],
    uniform: bool = False,
) -> float:
    """Calculate the weighted Jaccard similarity between two fact sets."""
    union = facts_a | facts_b

    # Define similarity as zero when both fact sets are empty.
    if not union:
        return 0.0

    intersection = facts_a & facts_b

    # Sum the weights of shared facts and all distinct facts.
    numerator = sum(get_feature_weight(fact, uniform) for fact in intersection)
    denominator = sum(get_feature_weight(fact, uniform) for fact in union)

    return numerator / denominator


def rank_candidates(
    lost: ProcessedReport,
    found_pool: List[ProcessedReport],
    use_pruning: bool = True,
    uniform_weights: bool = False,
) -> List[Tuple[str, float]]:
    """Rank found reports by similarity to a lost report.

    Returns a list of (found_id, score) tuples in descending score order.
    Ties are resolved by found report ID.
    """
    rankings: List[Tuple[str, float]] = []

    for found in found_pool:
        # Exclude candidates that violate the hard compatibility constraints.
        if use_pruning and not is_compatible(lost, found):
            continue

        # Calculate similarity using the selected feature-weighting scheme.
        score = weighted_jaccard(
            lost.facts,
            found.facts,
            uniform=uniform_weights,
        )

        # Retain all compatible candidates, including those with zero scores.
        rankings.append((found.report.id, score))

    # Sort by descending similarity, then by report ID for deterministic results.
    return sorted(rankings, key=lambda candidate: (-candidate[1], candidate[0]))

