
"""Data ingestion utilities for the Campus Lost and Found Matcher.

Place this file at src/loader.py alongside src/models.py.
"""

import csv
import json
import re
from datetime import date
from typing import Dict, List, Set, Tuple

from .models import Fact, Report, Rule


def load_reports(filepath: str) -> Tuple[List[Report], List[Report]]:
    """Load reports.csv and return (lost_reports, found_reports).

    Expected columns: id, domain, date, zone, text.
    Leading/trailing whitespace is trimmed; entirely blank rows are skipped.
    """
    # Store lost and found reports separately.
    lost_reports: List[Report] = []
    found_reports: List[Report] = []

    # utf-8-sig supports CSV files with or without a UTF-8 BOM.
    # newline="" allows the csv module to handle line endings correctly.
    with open(filepath, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        # Check that the CSV contains all required columns.
        required = {"id", "domain", "date", "zone", "text"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"reports.csv must contain columns: {sorted(required)}")

        # CSV line numbering starts at 2 because line 1 contains the header.
        for line_number, row in enumerate(reader, start=2):

            # Ignore rows that contain no data.
            if all(not str(value or "").strip() for value in row.values()):
                continue

            # Reject rows with missing or malformed required values.
            if any(not isinstance(row[field], str) for field in required):
                raise ValueError(f"Missing or malformed value on CSV line {line_number}")

            # Remove unnecessary whitespace from each required field.
            values = {field: row[field].strip() for field in required}

            # Convert the date string into a Python date object.
            # The expected format is YYYY-MM-DD.
            try:
                report_date = date.fromisoformat(values["date"])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid date on CSV line {line_number}: {values['date']!r}"
                ) from exc

            # Create a Report object using the cleaned CSV values.
            report = Report(
                id=values["id"],
                domain=values["domain"],
                date=report_date,
                zone=values["zone"],
                text=values["text"],
            )

            # Classify reports using their ID prefixes.
            if report.id.startswith("L"):
                lost_reports.append(report)
            elif report.id.startswith("F"):
                found_reports.append(report)
            else:
                # Reject IDs that do not identify a lost or found report.
                raise ValueError(
                    f"Unknown report ID on CSV line {line_number}: {report.id!r}; "
                    "expected prefix L or F"
                )

    # Return the two report collections.
    return lost_reports, found_reports


def _parse_facts(value: object, rule_id: str, field: str) -> Set[Fact]:
    """Convert JSON [predicate, value] pairs into a set of Fact tuples."""
    # Each fact must be represented as a list containing two strings.
    if not isinstance(value, list):
        raise ValueError(f"Rule {rule_id}: {field} must be a list")

    facts: Set[Fact] = set()

    for pair in value:
        # Validate the structure of each fact before converting it.
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(part, str) for part in pair)):
            raise ValueError(f"Rule {rule_id}: invalid {field} fact: {pair!r}")

        # Convert the JSON list into a tuple and store it as a fact.
        # A set automatically removes duplicate facts.
        facts.add((pair[0], pair[1]))

    return facts


def load_rules(filepath: str) -> List[Rule]:
    """Load rules.json into Rule objects with tuple facts."""
    # Read the JSON file and convert its contents into Python objects.
    with open(filepath, "r", encoding="utf-8-sig") as file:
        payload = json.load(file)

    # The rules file must contain a list of rule objects.
    if not isinstance(payload, list):
        raise ValueError("rules.json must contain a JSON list")

    rules: List[Rule] = []

    # Validate and convert each rule entry.
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Rule entry {index} must be an object")

        # Check that all required rule fields are present.
        for field in ("id", "antecedents", "consequents", "description"):
            if field not in item:
                raise ValueError(f"Rule entry {index} is missing {field!r}")

        rule_id = item["id"]

        # Rule ID and description must be strings.
        if not isinstance(rule_id, str) or not isinstance(item["description"], str):
            raise ValueError(f"Rule entry {index}: id and description must be strings")

        # Convert antecedents and consequents into sets of Fact tuples.
        # This matches the data structure used by symbolic inference.
        rules.append(Rule(
            id=rule_id,
            antecedents=_parse_facts(item["antecedents"], rule_id, "antecedents"),
            consequents=_parse_facts(item["consequents"], rule_id, "consequents"),
            description=item["description"],
        ))

    return rules


def load_stopwords(filepath: str) -> Set[str]:
    """Load nonempty stopword lines, stripped and lowercased."""
    # Read one stopword per line, normalize to lowercase,
    # and store the words in a set for efficient lookup.
    with open(filepath, "r", encoding="utf-8-sig") as file:
        return {line.strip().lower() for line in file if line.strip()}


def load_ground_truth(filepath: str) -> Dict[str, Tuple[str, Set[str]]]:
    """Map lost_id -> (found_id, set of expected rule IDs).

    Supports expected_rules written as R01;R02, R01|R02, R01,R02,
    or as a JSON array such as ["R01", "R02"]. Blank means no rules.
    """
    # Each lost report maps to its correct found report
    # and the set of rules expected during inference.
    ground_truth: Dict[str, Tuple[str, Set[str]]] = {}

    with open(filepath, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        # Check that the ground truth CSV has the required columns.
        required = {"lost_id", "found_id", "expected_rules"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"ground_truth.csv must contain columns: {sorted(required)}")

        for line_number, row in enumerate(reader, start=2):

            # Skip rows that are completely blank.
            if all(not str(value or "").strip() for value in row.values()):
                continue

            # Reject rows with missing or malformed required values.
            if any(not isinstance(row[field], str) for field in required):
                raise ValueError(f"Missing or malformed value on CSV line {line_number}")

            # Clean the report IDs and expected rule string.
            lost_id = row["lost_id"].strip()
            found_id = row["found_id"].strip()
            raw_rules = row["expected_rules"].strip()

            # Both report IDs are required for a valid ground truth entry.
            if not lost_id or not found_id:
                raise ValueError(f"Missing lost_id or found_id on CSV line {line_number}")

            # Each lost report should have only one ground truth mapping.
            if lost_id in ground_truth:
                raise ValueError(f"Duplicate lost_id on CSV line {line_number}: {lost_id}")

            # Support expected rules stored as a JSON array.
            if raw_rules.startswith("["):
                rule_list = json.loads(raw_rules)

                # Ensure the decoded JSON is a list of strings.
                if not isinstance(rule_list, list) or not all(isinstance(r, str) for r in rule_list):
                    raise ValueError(f"Invalid expected_rules on CSV line {line_number}")

                # Remove whitespace and ignore empty rule IDs.
                expected_rules = {rule.strip() for rule in rule_list if rule.strip()}

            else:
                # Also support rule IDs separated by semicolons,
                # vertical bars, or commas.
                expected_rules = {
                    rule.strip() for rule in re.split(r"[;|,]", raw_rules) if rule.strip()
                }

            # Store the correct found report and its expected inference rules.
            ground_truth[lost_id] = (found_id, expected_rules)

    return ground_truth
