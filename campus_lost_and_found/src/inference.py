
"""Stage 1: symbolic inference for the Lost and Found Matcher.

Implements the three contracts in the project's Module 4 specification:
1. initialize_working_memory
2. forward_chain
3. is_compatible
"""

from typing import List, Set

from .models import Fact, ProcessedReport, Report, Rule
from .preprocessor import preprocess_text


def initialize_working_memory(
    report: Report, stopwords: Set[str], include_zone: bool = True
) -> ProcessedReport:
    """Convert a report into tokens and initial symbolic facts.

    The preprocessor generates unigrams and contiguous bigrams.
    Each token is stored as a ('token', value) fact.
    The zone fact can be excluded for ablation experiments.
    """
    # Extract tokens from the report description.
    tokens = preprocess_text(report.text, stopwords)

    # Convert each token into a symbolic fact.
    facts: Set[Fact] = {("token", token) for token in tokens}

    # Include the report's zone when zone information is enabled.
    if include_zone:
        facts.add(("zone", report.zone))

    # Create the processed report with an empty inference trace.
    return ProcessedReport(report=report, tokens=tokens, facts=facts, trace=[])


def forward_chain(
    proc_report: ProcessedReport, rules: List[Rule]
) -> ProcessedReport:
    """Apply rules repeatedly until no new facts can be inferred.

    The ProcessedReport is updated in place and returned.
    Each productive rule is recorded once in the inference trace.
    """
    # Keep track of rules that have already fired.
    # Existing trace entries are included to avoid firing them again.
    fired_rules = set(proc_report.trace)

    while True:
        # Track whether this pass adds any new facts.
        new_facts_added = False

        for rule in rules:
            # Skip rules that have already been applied.
            if rule.id in fired_rules:
                continue

            # A rule can fire when all antecedents are known
            # and its consequents are not already fully present.
            if (rule.antecedents.issubset(proc_report.facts)
                    and not rule.consequents.issubset(proc_report.facts)):

                # Add the rule's inferred facts to working memory.
                proc_report.facts.update(rule.consequents)

                # Record the rule in the order it fired.
                proc_report.trace.append(rule.id)
                fired_rules.add(rule.id)

                # Mark that this pass produced new facts.
                new_facts_added = True

        # Stop when a complete pass produces no new facts.
        if not new_facts_added:
            break

    return proc_report


def is_compatible(lost: ProcessedReport, found: ProcessedReport) -> bool:
    """Check whether a lost report and found report are compatible.

    Return False if any hard constraint rules out the pair.
    Missing concept or color facts do not cause rejection.
    """
    # 1. A found report cannot be dated before the lost report.
    if found.report.date < lost.report.date:
        return False

    # 2. Reject reports with different known item domains.
    # Unknown domains are allowed because they cannot establish a clash.
    if (lost.report.domain != "unknown"
            and found.report.domain != "unknown"
            and lost.report.domain != found.report.domain):
        return False

    # 3. Reject disjoint inferred concepts only when both reports
    # contain at least one concept fact.
    lost_concepts = {v for p, v in lost.facts if p == "concept"}
    found_concepts = {v for p, v in found.facts if p == "concept"}

    if lost_concepts and found_concepts and lost_concepts.isdisjoint(found_concepts):
        return False

    # 4. Reject disjoint inferred colors only when both reports
    # contain at least one color fact.
    lost_colors = {v for p, v in lost.facts if p == "color"}
    found_colors = {v for p, v in found.facts if p == "color"}

    if lost_colors and found_colors and lost_colors.isdisjoint(found_colors):
        return False

    # The pair passes all hard compatibility constraints.
    return True

