import base64, json, litellm

VLM_MODEL = "anthropic/claude-sonnet-5-5"   # or "openai/gpt-4o", "ollama/qwen2.5vl"

# Open vocabulary: the model names whatever it sees. No label list, no domain fields.
SCENE_GRAPH = """List every distinct object in this image. Reply with JSON only:
{"objects": [{"id": 1, "phrase": "short noun phrase with its key attributes",
              "attributes": {"<attribute>": "<value>", ...}}],
 "relations": [{"subject": 1, "predicate": "<spatial or action verb>", "object": 2}],
 "caption": "one factual sentence"}"""

def ask_vlm(prompt: str, image_paths: list[str]) -> dict:
    content = [{"type": "text", "text": prompt}]
    for p in image_paths:
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    resp = litellm.completion(model=VLM_MODEL, temperature=0,
                              messages=[{"role": "user", "content": content}])
    text = resp.choices[0].message.content
    return json.loads(text[text.find("{"): text.rfind("}") + 1])

def describe(path: str) -> dict:
    return ask_vlm(SCENE_GRAPH, [path])
