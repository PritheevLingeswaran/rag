"""Many people asking at once: how long do answers take, and does the app stay responsive?

    SMARTRAG_TOKEN=srg_... python ops/loadtest.py --workspace 2 --users 5 "Question one?" "Question two?"

Every user asks one question at the same moment. Needs only Python. Each question costs one AI answer.
The token is a personal API token (Settings > Account); leave it out when login is off.
"""
import argparse
import json
import os
import statistics
import threading
import time
import urllib.error
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("questions", nargs="+")
p.add_argument("--url", default="http://localhost:5174")
p.add_argument("--workspace", type=int, required=True)
p.add_argument("--users", type=int, default=5)
p.add_argument("--timeout", type=int, default=280)
a = p.parse_args()

HEADERS = {"Content-Type": "application/json"}
if os.environ.get("SMARTRAG_TOKEN"):
    HEADERS["Authorization"] = "Bearer " + os.environ["SMARTRAG_TOKEN"]


def call(path, body=None):
    started = time.monotonic()
    try:
        req = urllib.request.Request(a.url + path, json.dumps(body).encode() if body else None, HEADERS)
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            return time.monotonic() - started, json.load(r), None
    except urllib.error.HTTPError as e:
        return time.monotonic() - started, None, f"HTTP {e.code} {e.read(200).decode(errors='replace')}"
    except Exception as e:  # noqa: BLE001 - every failure is a result here
        return time.monotonic() - started, None, repr(e)


answers, pages, done = [], [], threading.Event()


def ask(i):
    seconds, data, error = call(f"/api/v1/rag/chat/{a.workspace}", {"message": a.questions[i % len(a.questions)], "new_chat": True})
    if not error and not (data or {}).get("answer", "").strip():
        error = "empty answer"
    answers.append((seconds, error))
    print(f"user {i + 1:>2}: {seconds:6.1f} s  {error or 'ok, ' + str(len(data.get('sources', []))) + ' sources'}", flush=True)


def browse():
    while not done.wait(1):
        pages.append(call("/api/v1/workspaces"))


watcher = threading.Thread(target=browse)
watcher.start()
users = [threading.Thread(target=ask, args=(i,)) for i in range(a.users)]
for t in users:
    t.start()
for t in users:
    t.join()
done.set()
watcher.join()
times = sorted(s for s, e in answers if not e)
print(f"\n{len(times)}/{a.users} answered" + (f"; fastest {times[0]:.0f} s, middle {statistics.median(times):.0f} s, slowest {times[-1]:.0f} s" if times else ""))
if pages:
    print(f"other pages meanwhile: {sum(1 for p in pages if p[2])} of {len(pages)} failed, slowest {max(p[0] for p in pages):.1f} s")
raise SystemExit(len(times) != a.users)
