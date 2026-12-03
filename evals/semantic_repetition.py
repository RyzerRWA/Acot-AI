"""Screen every reply pair for close meaning or overlap in retrieved record IDs."""
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag.embeddings.embedding_model import EmbeddingModel


def rows(path):
    return sorted((json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()),
                  key=lambda row: row["id"])


def normal(text):
    return re.sub(r"\s+", " ", text.strip()).casefold()


_DATED_RECORD = re.compile(r"\b(?:contract started|sale recorded|recorded on|latest sale recorded)\s+(20\d\d-\d\d-\d\d)", re.I)
_PRICE = re.compile(r"\bAED\s+([\d,]+)\b", re.I)


def record_keys(row):
    keys = set()
    for kind in ("transactions", "projects", "documents", "brokers"):
        for item in (row.get("data") or {}).get(kind, []):
            if not isinstance(item, dict):
                continue
            identity = item.get("transaction_id") or item.get("project_key") or item.get("key") or item.get("id")
            if not identity and kind == "transactions" and item.get("date") and item.get("price"):
                identity = (item.get("project"), item["date"], item["price"], item.get("bedrooms"))
            if not identity and kind == "projects" and item.get("name"):
                identity = (normal(item["name"]), normal(item.get("community") or ""))
            if identity:
                keys.add((kind, str(identity)))
    for line in (row.get("answer") or "").splitlines():
        if not line.lstrip().startswith(("- ", "• ", "* ")):
            continue
        name = re.search(r"\*\*([^*]+)\*\*", line)
        date, amount = _DATED_RECORD.search(line), _PRICE.search(line)
        if name and date and amount and name.end() < amount.start():
            kind = "contract" if "contract started" in date[0].lower() else "sale"
            keys.add((kind, str((normal(name[1]), date[1], amount[1].replace(",", "")))))
    return keys


def audit(data, model):
    vectors = model.embed_documents([normal(row["answer"])[:4000] for row in data])
    matrix = np.asarray(vectors, dtype=float)
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(lengths, 1e-12)
    similarities = matrix @ matrix.T
    keys = [record_keys(row) for row in data]
    exact, overlap, nearby = [], [], []
    for a, b in combinations(range(len(data)), 2):
        first, second = data[a], data[b]
        same_session = first["group"] == second["group"]
        cosine = float(similarities[a, b])
        common = keys[a] & keys[b]
        pair = {"ids": [first["id"], second["id"]], "cosine": round(cosine, 3),
                "same_session": same_session, "common_records": len(common),
                "identical_record_set": bool(common and keys[a] == keys[b])}
        if normal(first["answer"]) == normal(second["answer"]):
            exact.append(pair)
        if common:
            overlap.append(pair)
        if cosine >= (0.63 if same_session else 0.79) or common:
            nearby.append(pair)
    return {"responses": len(data), "pairs_scanned": len(data) * (len(data) - 1) // 2,
            "exact_pairs": exact, "record_overlap_pairs": overlap,
            "review_candidates": sorted(nearby, key=lambda pair: -pair["cosine"])}


def main():
    output = Path(sys.argv[1])
    model = EmbeddingModel()
    result = {}
    for inp in sys.argv[2:]:
        data = rows(Path(inp))
        label = Path(inp).parent.name
        result[label] = audit(data, model)
        if any(row["id"].startswith("U") for row in data):
            result["after_workbook"] = audit([row for row in data if row["id"].startswith("AI-")], model)
            result["after_unseen"] = audit([row for row in data if row["id"].startswith("U")], model)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({key: (value["pairs_scanned"], len(value["review_candidates"])) for key, value in result.items()})


if __name__ == "__main__":
    main()
