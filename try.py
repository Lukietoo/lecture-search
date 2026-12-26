import json, sys, time, threading
from lecture_search import reader
k = int(sys.argv[1]); D = json.load(open("try.json"))["questions"][k::5]
r = reader.Reader(reader.find(download=True)); print(reader.MODEL, reader.on_disk(), reader.SIZE, flush=True)
def first():
    t = time.time(); r.choose("warm", ["a", "b"]); print("load", round(time.time() - t, 1), flush=True)
th = threading.Thread(target=first); th.start(); th.join()
if k == 0:
    t = time.time(); print(r.write("Write one short quiz question about this, then its answer: Water plants in the morning, close to the soil, never on the leaves."), round(time.time() - t, 1), "s to write", flush=True)
    print("agree", r.agree("Is the sky blue? A. Yes B. No. Reply with the letter only."), flush=True)
for d in D:
    t = time.time(); s = r.choose(d["question"], [h[1] for h in d["hits"]])
    print("ROW", json.dumps([d["question"], s.tolist(), round(time.time() - t, 1)]), flush=True)
