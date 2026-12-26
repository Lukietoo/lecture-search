import sys, time
from huggingface_hub import snapshot_download
from lecture_search import reader
FOLDER = snapshot_download("mlx-community/Qwen3-4B-Instruct-2507-" + sys.argv[1])
import json, sys, time
from lecture_search import reader, tutor
D = json.load(open("quiz.json")); R = reader.Reader(FOLDER)
for s, text, q, a, given, want in D["check"]:
    t = time.time(); v, f = tutor.fields(R.write(tutor.CHECK.format(text=text, question=q, answer=a, given=given), 110), "Verdict", "Feedback")
    print("ok " if v and v[:1].upper() in want else "BAD", s, want, v, "|", given, "|", f, f"{time.time()-t:.0f}s", flush=True)
for text, q, a in D["verify"]:
    print("SURE", round(R.agree(tutor.VERIFY.format(text=text, question=q, answer=a)), 2), q, "->", a, flush=True)
for text in D["write"]:
    t = time.time(); q, a = tutor.fields(R.write(tutor.ASK.format(text=text), 160), "Question", "Answer"); s = time.time() - t
    print("WROTE", round(R.agree(tutor.VERIFY.format(text=text, question=q, answer=a)), 2) if a else "skip", f"{s:.0f}s", q, "->", a, flush=True)
