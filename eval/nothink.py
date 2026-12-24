"""Decode speed with reasoning off, per kind of text: python3 eval/nothink.py [reps]"""
import concurrent.futures as cf, json, os, statistics, sys, time, urllib.request
URL = os.environ.get("HY_URL", "http://127.0.0.1:8000")
P = {
 "code": ["Write a Python LRU cache class with get, put and unit tests.", "Write a Python script that parses a CSV of sales and prints totals per region.", "Implement Dijkstra's algorithm in Python with a small example."],
 "json": ["Return a JSON array of 12 fictional employees with id, name, role, email, salary and start_date. JSON only.", "Return a JSON config for a web shop with 10 products, each with sku, title, price, stock and tags. JSON only."],
 "html": ["Write a single-file HTML landing page with CSS for a coffee shop with a menu table.", "Write an HTML contact form page with CSS and JavaScript validation."],
 "prose": ["Write a 400-word story about a lighthouse keeper.", "Write a 400-word essay on why cities need trees."],
}
def one(prompt):
    body = {"model": "hy4.1-flash", "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 512,
            "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter(); first = last = None; n = 0
    for line in urllib.request.urlopen(req, timeout=300):
        if not line.startswith(b"data: {"): continue
        d = json.loads(line[6:])
        if d.get("usage"): n = d["usage"]["completion_tokens"]
        if d["choices"] and d["choices"][0]["delta"].get("content"):
            last = time.perf_counter(); first = first or last
    return n, first - start, (n - 1) / (last - first)
one("Say hi and count to twenty.")
for kind, prompts in P.items():
    r = [one(p) for p in prompts]
    print(json.dumps({"case": kind, "users": 1, "tok_s": round(statistics.mean(x[2] for x in r), 1), "each": [round(x[2], 1) for x in r]}), flush=True)
batch = [P["code"][0], P["json"][0], P["html"][0], P["prose"][0]]
start = time.perf_counter()
with cf.ThreadPoolExecutor(4) as ex: r = list(ex.map(one, batch))
print(json.dumps({"case": "mixed", "users": 4, "total_tok_s": round(sum(x[0] for x in r) / (time.perf_counter() - start), 1)}))
