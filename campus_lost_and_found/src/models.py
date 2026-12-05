# DS 170 Final Project

from typing import Tuple, Set, List
import datetime
from dataclasses import dataclass, field

# a fact is just a (predicate, value) pair, like ("color", "black") or ("token", "hydro_flask")
Fact = Tuple[str, str]  # (predicate, value), e.g., ("concept", "DRINK_CONTAINER")

# one lost or found report exactly as it was filed
# frozen so nothing can change it by accident once it's loaded
@dataclass(frozen=True)
class Report:
    id: str
    domain: str
    date: datetime.date
    zone: str
    text: str

# a report plus everything the system works out about it
# not frozen, because forward chaining keeps adding facts and trace entries as it goes
@dataclass
class ProcessedReport: 
    report: Report
    # the words and word pairs pulled out of the text
    tokens: Set[str] = field(default_factory=set)
    # tokens, the zone, and whatever the rules figured out (color, concept, etc.)
    facts: Set[Fact] = field(default_factory=set)
    # ids of the rules that fired, so we can see how it reached its conclusions
    trace: List[str] = field(default_factory=list)
    # default_factory gives each report its own fresh set/list, so they never share one by mistake

# one if-then rule: if all the antecedents are in the facts, add the consequents
# frozen because the rules are loaded once and shouldn't change while the system runs
@dataclass(frozen=True)
class Rule: 
    id: str
    antecedents: Set[Fact]
    consequents: Set[Fact]
    description: str