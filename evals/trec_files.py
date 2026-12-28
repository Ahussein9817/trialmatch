"""Read the TREC patient topics and the relevance judgments (qrels)."""

import xml.etree.ElementTree as ET
from pathlib import Path

# topic number -> trial id -> grade (0 not relevant, 1 excluded, 2 eligible)
Qrels = dict[str, dict[str, int]]


def load_topics(path: Path) -> dict[str, str]:
    """topic number -> patient description."""
    root = ET.fromstring(path.read_bytes())
    return {
        topic.attrib["number"]: " ".join("".join(topic.itertext()).split())
        for topic in root.iter("topic")
    }


def load_qrels(path: Path) -> Qrels:
    """Each line is: topic, unused column, trial id, grade."""
    qrels: Qrels = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        topic, _, nct_id, grade = line.split()
        if int(grade) not in (0, 1, 2):
            raise ValueError(f"unexpected grade in line: {line!r}")
        qrels.setdefault(topic, {})[nct_id] = int(grade)
    return qrels
