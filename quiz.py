import json, sys, time
from lecture_search import reader, tutor
D = json.load(open("quiz.json")); k = int(sys.argv[1]); R = reader.Reader(reader.find(download=True))
for s, text, q, a, given, want in D["check"][k::3]:
    t = time.time(); v, f = tutor.fields(R.write(tutor.CHECK.format(text=text, question=q, answer=a, given=given), 110), "Verdict", "Feedback")
    print("ok " if v and v[:1].upper() in want else "BAD", s, want, v, "|", given, "|", f, f"{time.time()-t:.0f}s", flush=True)
for text, q, a in D["verify"][k::3]:
    print("SURE", round(R.agree(tutor.VERIFY.format(text=text, question=q, answer=a)), 2), q, "->", a, flush=True)
for text in D["write"][k::3]:
    t = time.time(); q, a = tutor.fields(R.write(tutor.ASK.format(text=text), 160), "Question", "Answer"); s = time.time() - t
    print("WROTE", round(R.agree(tutor.VERIFY.format(text=text, question=q, answer=a)), 2) if a else "skip", f"{s:.0f}s", q, "->", a, flush=True)
