"""
Build rag.chunks from public.propai_project_details: one passage per kind of fact per project
(overview, description, amenities, highlights, layouts, payment plan, service charges, developer),
each prefixed with "Project (Master, Area) by Developer" so it can be found without context
(Anthropic, Contextual Retrieval, 2024). Embeds with text-embedding-3-small.

Resumable and incremental: only new or changed passages are embedded; passages that no longer
exist are deleted. Run after scripts/propai_project_details.py.

    python scripts/build_rag_chunks.py [--limit N]
"""
import json
import os
import re
import sys

import psycopg
from dotenv import dotenv_values
from openai import OpenAI

here = os.path.dirname(__file__)
env = {**dotenv_values(os.path.join(here, "..", ".env")), **os.environ}
DB = env["DATABASE_URL"]
MODEL = env.get("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
MAX_CHARS = 1200
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None


def clean(value) -> str:
    if value is None:
        return ""
    text = str(value).replace("‑", "-")
    return re.sub(r"[ \t]+", " ", text).strip()


def money(value) -> str:
    try:
        return f"AED {float(value):,.0f}"
    except (TypeError, ValueError):
        return ""


def numbered(payload: dict, prefix: str) -> list[str]:
    keys = sorted((k for k in payload if re.fullmatch(rf"{prefix}_\d+", k)), key=lambda k: int(k.rsplit("_", 1)[1]))
    return [clean(payload[k]) for k in keys if clean(payload[k])]


def split(text: str) -> list[str]:
    """Split long text on line, then sentence boundaries, into pieces of at most MAX_CHARS."""
    if len(text) <= MAX_CHARS:
        return [text]
    pieces, current = [], ""
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        if current and len(current) + len(part) + 1 > MAX_CHARS:
            pieces.append(current.strip())
            current = ""
        current += part + " "
    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunks_for(location_key: str, p: dict, web_amenities) -> list[dict]:
    name = clean(p.get("project_name_label"))
    if not name:
        return []
    master, area, developer = clean(p.get("master_project_label")), clean(p.get("area_name_label")), clean(p.get("developer_group"))
    where = ", ".join(x for x in (master, area) if x)
    header = f"{name}" + (f" ({where})" if where else "") + (f" by {developer}" if developer else "") + ". "
    out = []

    def add(kind, body, source="prop-ai"):
        body = clean(body)
        if not body:
            return
        for i, piece in enumerate(split(body)):
            out.append({"id": f"{location_key}#{kind}#{i}", "kind": kind, "text": header + piece, "source": source})

    facts = []
    for label, key in (("Status", "status_group"), ("Off-plan status", "offplan_status"), ("Development status", "development_status"),
                       ("Property types", "property_types"), ("Usage", "project_usage"), ("Delivery", "delivery_status"),
                       ("Floors", "building_floors_developer")):
        if clean(p.get(key)):
            facts.append(f"{label}: {clean(p.get(key))}.")
    if clean(p.get("offplan_completion_date")):
        facts.append(f"Developer completion date: {clean(p['offplan_completion_date'])[:10]}.")
    if clean(p.get("propai_estimated_completion")):
        facts.append(f"Prop-AI estimated completion: {clean(p['propai_estimated_completion'])[:10]}"
                     + (f" (range {clean(p.get('propai_estimate_early'))[:10]} to {clean(p.get('propai_estimate_late'))[:10]})"
                        if p.get("propai_estimate_early") and p.get("propai_estimate_late") else "") + ".")
    if p.get("total_units_developer"):
        facts.append(f"Total units: {int(float(p['total_units_developer']))}.")
    add("overview", " ".join(facts))

    add("description", "\n".join(x for x in (clean(p.get("executive_summary")), clean(p.get("project_description_en")),
                                              clean(p.get("project_details"))) if x))

    amenities = numbered(p, "amenities")
    if amenities:
        add("amenities", "Amenities: " + ", ".join(amenities) + ".")
    web = [clean(a) for a in (web_amenities or []) if clean(a)]
    if web:
        add("amenities_web", "Amenities listed on the developer's website: " + ", ".join(web) + ".", source="web")

    highlights = numbered(p, "highlight") + numbered(p, "value_proposition")
    if highlights:
        add("highlights", "Highlights: " + " ".join(h if h.endswith(".") else h + "." for h in highlights))

    layouts = []
    for row in p.get("layouts") or []:
        if not isinstance(row, dict):
            continue
        label = " ".join(x for x in (clean(row.get("rooms_en_type")), clean(row.get("property_type_prop-ai")),
                                      clean(row.get("layout_type"))) if x)
        price = money(row.get("starting_price_from"))
        size = row.get("total_size_sqft_from")
        bits = [b for b in (f"from {price}" if price else "", f"{float(size):,.0f} sqft" if size else "") if b]
        if label:
            layouts.append(f"{label}: {', '.join(bits)}" if bits else label)
    if layouts:
        add("layouts", "Unit layouts with developer starting prices: " + "; ".join(layouts) + ".")

    plans = []
    for row in p.get("payment_plan_details") or []:
        if not isinstance(row, dict):
            continue
        pct = lambda k: f"{float(row[k]) * 100:.0f}%" if row.get(k) is not None else None
        # Prop-AI's pre_handover share already includes the down payment (80/20 = 20% down + 60% more, then 20%).
        before = pct("pre_handover")
        if before and pct("down_payment"):
            before += f" (including {pct('down_payment')} down payment)"
        parts = [f"{v} {label}" for v, label in ((before, "before handover"), (pct("on_handover"), "on handover"),
                                                 (pct("post_handover"), "after handover")) if v]
        plans.append(f"{clean(row.get('payment_plan')) or 'Plan'}: " + ", ".join(parts))
    if plans:
        add("payment_plan", "Payment plan: " + "; ".join(plans) + ".")

    if p.get("service_charges_with_ac"):
        year = clean(p.get("service_charges_budget_year"))
        add("service_charges", f"Service charges: AED {float(p['service_charges_with_ac']):.2f} per sq ft per year including AC"
            + (f" ({year} budget)." if year else "."))

    if clean(p.get("developer_details")):
        add("developer", "About the developer: " + clean(p.get("developer_details")))
    for c in out:
        c.update(location_key=location_key, project_name=name, master=master or None, area=area or None, developer=developer or None)
    return out


def main():
    client = OpenAI(api_key=env["OPENAI_API_KEY"], base_url=env.get("OPENAI_BASE_URL") or None)
    with psycopg.connect(DB, autocommit=True) as c:
        c.execute(open(os.path.join(here, "..", "migrations", "019_rag_chunks.sql")).read())
        rows = c.execute("select location_key, payload, web_amenities from public.propai_project_details order by 1"
                         + (f" limit {int(limit)}" if limit else "")).fetchall()
        wanted = [ch for lk, p, web in rows for ch in chunks_for(lk, p or {}, web)]
        have = dict(c.execute("select id, text from rag.chunks where embedding is not null").fetchall())
        todo = [ch for ch in wanted if have.get(ch["id"]) != ch["text"]]
        print(f"{len(rows)} projects, {len(wanted)} passages, {len(todo)} to embed", flush=True)
        for start in range(0, len(todo), 256):
            batch = todo[start:start + 256]
            vectors = client.embeddings.create(model=MODEL, input=[ch["text"] for ch in batch]).data
            with c.cursor() as cur:
                cur.executemany(
                    "insert into rag.chunks (id, location_key, project_name, master, area, developer, chunk_type, text, source, embedding, updated_at) "
                    "values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector, now()) on conflict (id) do update set "
                    "project_name=excluded.project_name, master=excluded.master, area=excluded.area, developer=excluded.developer, "
                    "chunk_type=excluded.chunk_type, text=excluded.text, source=excluded.source, embedding=excluded.embedding, updated_at=now()",
                    [(ch["id"], ch["location_key"], ch["project_name"], ch["master"], ch["area"], ch["developer"], ch["kind"],
                      ch["text"], ch["source"], json.dumps(v.embedding)) for ch, v in zip(batch, vectors)])
            print(f"  embedded {min(start + 256, len(todo))}/{len(todo)}", flush=True)
        if not limit:
            keep = [ch["id"] for ch in wanted]
            gone = c.execute("delete from rag.chunks where not (id = any(%s))", (keep,)).rowcount
            print(f"removed {gone} stale passages", flush=True)


if __name__ == "__main__":
    main()
