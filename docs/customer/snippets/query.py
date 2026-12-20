import array, math, re

PLAN_PROMPT = """Turn the question into a search plan over an image index. JSON only:
{"must": ["noun phrase", ...], "must_not": ["noun phrase", ...],
 "metadata": {"<key>": "<value>"}, "since_days": null, "op": "find|count"}
Each phrase is ONE object with its attributes. Question: """

REGION_P = 0.01     # one global, recall-oriented cut; VLM verification adds precision
OBJECT_COS = 0.60

def region_cos_min(p=REGION_P):
    """SigLIP probability -> cosine cut-off: p = sigmoid(cos * scale + bias)."""
    return (math.log(p / (1 - p)) - float(sig.logit_bias)) / float(sig.logit_scale.exp())

def search(conn, plan: dict, k: int = 20) -> list[tuple]:
    phrases = plan.get("must", []) + plan.get("must_not", [])
    vecs = embed_phrases(phrases) if phrases else []
    cols, binds = [], {"rmin": region_cos_min(), "omin": OBJECT_COS}
    for n, phrase in enumerate(phrases):          # best region and best object per phrase
        cols.append(f"""(SELECT MAX(1 - VECTOR_DISTANCE(r.embedding, :v{n}, COSINE))
                         FROM image_region r WHERE r.image_id = i.image_id) AS r{n},
                        (SELECT MAX(1 - VECTOR_DISTANCE(o.phrase_embedding,
                                VECTOR_EMBEDDING({TEXT_MODEL} USING :p{n} AS data), COSINE))
                         FROM image_object o WHERE o.image_id = i.image_id) AS o{n}""")
        binds |= {f"v{n}": array.array("f", vecs[n].tolist()), f"p{n}": phrase}
    hit = lambda n: f"(NVL(r{n}, -1) >= :rmin OR NVL(o{n}, -1) >= :omin)"
    n_must = len(plan.get("must", []))
    where = [hit(n) for n in range(n_must)] + \
            [f"NOT {hit(n)}" for n in range(n_must, len(phrases))]
    filters = []
    for key, val in plan.get("metadata", {}).items():
        assert re.fullmatch(r"\w+", key)          # keys become JSON paths
        filters.append(f"JSON_VALUE(i.metadata, '$.{key}') = :m_{key}"); binds[f"m_{key}"] = str(val)
    if plan.get("since_days"):
        filters.append("i.captured_at > SYSTIMESTAMP - NUMTODSINTERVAL(:days, 'DAY')")
        binds["days"] = plan["since_days"]
    rank = f"LEAST({', '.join(f'NVL(r{n}, -1)' for n in range(n_must))})" if n_must > 1 \
        else ("NVL(r0, -1)" if n_must else "captured_at")
    sql = f"""WITH scored AS (
                SELECT i.image_id, i.uri, i.captured_at{''.join(', ' + c for c in cols)}
                FROM image i WHERE {' AND '.join(filters) or '1 = 1'})
              SELECT image_id, uri FROM scored
              WHERE {' AND '.join(where) or '1 = 1'}
              ORDER BY {rank} DESC FETCH FIRST {int(k)} ROWS ONLY"""
    with conn.cursor() as cur:
        cur.execute(sql, binds)
        return cur.fetchall()

def answer(conn, question: str):
    plan = ask_vlm(PLAN_PROMPT + question, [])            # text-only call -> plan
    hits = search(conn, plan, k=100_000 if plan.get("op") == "count" else 20)
    checked = [{"image_id": i, **ask_vlm(
        f'Question: "{question}". Does this image satisfy it? Reply JSON: '
        '{"match": "yes|no|unsure", "evidence": "..."}', [uri])} for i, uri in hits[:5]]
    yes = [c for c in checked if c["match"] == "yes"]
    return len(hits) if plan.get("op") == "count" else yes   # [] => "no match"
