import array, json

TEXT_MODEL = "ALL_MINILM_L12_V2"          # any ONNX text model loaded into the database

def ingest(conn, image_id, captured_at, path, img, metadata: dict):
    boxes = propose_regions(img)                          # layer 1: regions
    vecs = embed_regions(img, boxes)
    g = describe(path)                                    # layer 2: scene graph
    W, H = img.size
    with conn.cursor() as cur:
        cur.execute("""INSERT INTO image (image_id, captured_at, uri, metadata, caption,
                       pipeline_version) VALUES (:1, :2, :3, :4, :5, 'v1')""",
                    [image_id, captured_at, path, json.dumps(metadata), g["caption"]])
        cur.executemany("""INSERT INTO image_region VALUES (:1, :2, :3, :4, :5)""",
            [(image_id, i, json.dumps(b), (b[2]-b[0]) * (b[3]-b[1]) / (W*H),
              array.array("f", v.tolist())) for i, (b, v) in enumerate(zip(boxes, vecs))])
        cur.executemany(f"""INSERT INTO image_object VALUES (:1, :2, :3, :4,
                            VECTOR_EMBEDDING({TEXT_MODEL} USING :3 AS data))""",
            [(image_id, o["id"], o["phrase"], json.dumps(o.get("attributes", {})))
             for o in g["objects"]])
        cur.executemany(f"""INSERT INTO image_relation VALUES (:1, :2, :3, :4,
                            VECTOR_EMBEDDING({TEXT_MODEL} USING :3 AS data))""",
            [(image_id, r["subject"], r["predicate"], r["object"]) for r in g["relations"]])
    conn.commit()
