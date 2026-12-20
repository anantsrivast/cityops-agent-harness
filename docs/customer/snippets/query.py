import array, math, re

PLAN_PROMPT = """Turn the question into a search plan over an image index. JSON only:
{"must": ["noun phrase", ...], "must_not": ["noun phrase", ...],
 "relations": [{"subject": "<a must phrase>", "predicate": "<verb or preposition>",
                "object": "<a must phrase>"}],
 "metadata": {"<key>": "<value>"}, "since_days": null, "op": "find|count"}
Each phrase is ONE object with its attributes. Question: """

REGION_P = 0.01     # one global, recall-oriented cut; VLM verification adds precision
OBJECT_COS = 0.60   # text similarity cut for scene-graph phrases and predicates

def region_cos_min(p=REGION_P):
    """SigLIP probability -> cosine cut-off: p = sigmoid(cos * scale + bias)."""
    return (math.log(p / (1 - p)) - float(sig.logit_bias)) / float(sig.logit_scale.exp())

def _text_sim(col, bind):
    return f"1 - VECTOR_DISTANCE({col}, VECTOR_EMBEDDING({TEXT_MODEL} USING :{bind} AS data), COSINE)"

def build_sql(plan: dict, k: int):
    phrases = plan.get("must", []) + plan.get("must_not", [])
    vecs = embed_phrases(phrases) if phrases else []
    cols, binds = [], {"rmin": region_cos_min(), "omin": OBJECT_COS}
    for n, phrase in enumerate(phrases):
        # Region index (visual) and scene graph (text): best match per phrase from each.
        cols.append(f"""(SELECT MAX(1 - VECTOR_DISTANCE(r.embedding, :v{n}, COSINE))
                         FROM image_region r WHERE r.image_id = i.image_id) AS r{n},
                        (SELECT MAX({_text_sim('o.phrase_embedding', f'p{n}')})
                         FROM image_object o WHERE o.image_id = i.image_id) AS o{n}""")
        binds |= {f"v{n}": array.array("f", vecs[n].tolist()), f"p{n}": phrase}
    n_must = len(plan.get("must", []))
    if plan.get("op") == "count" and n_must:
        # Counts come from the scene graph: one row per object the VLM listed.
        cols.append(f"""(SELECT COUNT(*) FROM image_object o WHERE o.image_id = i.image_id
                         AND {_text_sim('o.phrase_embedding', 'p0')} >= :omin) AS n_objects""")
    hit = lambda n: f"(NVL(r{n}, -1) >= :rmin OR NVL(o{n}, -1) >= :omin)"
    where = [hit(n) for n in range(n_must)] + \
            [f"NOT {hit(n)}" for n in range(n_must, len(phrases))]

    filters = []
    for j, rel in enumerate(plan.get("relations", [])):
        # Relations exist only in the scene graph: subject, object and predicate
        # are all matched by meaning, so "beside" satisfies "next to".
        filters.append(f"""EXISTS (
            SELECT 1 FROM image_relation rel
            JOIN image_object s ON s.image_id = rel.image_id AND s.object_id = rel.subject_id
            JOIN image_object o ON o.image_id = rel.image_id AND o.object_id = rel.object_id
            WHERE rel.image_id = i.image_id
              AND {_text_sim('s.phrase_embedding', f'rs{j}')} >= :omin
              AND {_text_sim('o.phrase_embedding', f'ro{j}')} >= :omin
              AND {_text_sim('rel.predicate_embedding', f'rp{j}')} >= :omin)""")
        binds |= {f"rs{j}": rel["subject"], f"ro{j}": rel["object"], f"rp{j}": rel["predicate"]}
    for key, val in plan.get("metadata", {}).items():
        assert re.fullmatch(r"\w+", key)          # keys become JSON paths
        filters.append(f"JSON_VALUE(i.metadata, '$.{key}') = :m_{key}"); binds[f"m_{key}"] = str(val)
    if plan.get("since_days"):
        filters.append("i.captured_at > SYSTIMESTAMP - NUMTODSINTERVAL(:days, 'DAY')")
        binds["days"] = plan["since_days"]

    rank = f"LEAST({', '.join(f'NVL(r{n}, -1)' for n in range(n_must))})" if n_must > 1 \
        else ("NVL(r0, -1)" if n_must else "captured_at")
    out = "image_id, uri" + (", n_objects" if plan.get("op") == "count" and n_must else "")
    sql = f"""WITH scored AS (
                SELECT i.image_id, i.uri, i.captured_at{''.join(', ' + c for c in cols)}
                FROM image i WHERE {' AND '.join(filters) or '1 = 1'})
              SELECT {out} FROM scored
              WHERE {' AND '.join(where) or '1 = 1'}
              ORDER BY {rank} DESC FETCH FIRST {int(k)} ROWS ONLY"""
    return sql, binds

def search(conn, plan: dict, k: int = 20) -> list[tuple]:
    sql, binds = build_sql(plan, k)
    with conn.cursor() as cur:
        cur.execute(sql, binds)
        return cur.fetchall()

def answer(conn, question: str):
    plan = ask_vlm(PLAN_PROMPT + question, [])            # text-only call -> plan
    if plan.get("op") == "count":                         # SQL only, no verification
        return sum(row[2] for row in search(conn, plan, k=100_000))
    hits = search(conn, plan)
    checked = [{"image_id": i, **ask_vlm(
        f'Question: "{question}". Does this image satisfy it? Reply JSON: '
        '{"match": "yes|no|unsure", "evidence": "..."}', [uri])} for i, uri, *_ in hits[:5]]
    return [c for c in checked if c["match"] == "yes"]    # [] => "no match"
