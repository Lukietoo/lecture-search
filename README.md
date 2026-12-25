# lecture-search

Ask a question about a long recording and jump to the moment that answers it.

It transcribes the recording on your computer, splits the transcript into short passages, and ranks them by meaning and by keywords. Nothing is uploaded and there is nothing to pay for. The first run downloads two models, one for speech and one for search.

## Run it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org).

```
pip install .
lecture-search add "Lecture 1.mp4"
lecture-search open
```

Then go to http://127.0.0.1:8000. To search from the terminal, use `lecture-search ask "what is a linear combination"`.

If you stop a transcription, run the same `add` command again and it continues from the last five-minute chunk.

After updating lecture-search, run `lecture-search reindex` to rebuild the search files from the saved transcripts.

If you have added more than one recording, choose one with `--in`, for example `lecture-search open --in lecture-1`.

## How well it works so far

Measured on six 40 to 50 minute lectures from MIT 18.06 by Gilbert Strang. There are 60 questions in [eval/questions.json](eval/questions.json), written from the captions, each with the time or times its answer starts. A result is right if it starts within 30 seconds of one of those.

Search was tuned on three lectures. These are the scores on the other three, 30 questions:

| | First result is right | Right one in the top 3 |
| --- | --- | --- |
| Keywords only | 14 of 30 | 21 of 30 |
| This search | 19 of 30 | 26 of 30 |

When the first result is wrong, it is usually the right topic at a later mention, a minute or two after the explanation starts.

Things that were tried and did not clearly help: a cross-encoder reranker, a larger embedding model, 60-second and 20-second passages, and stepping back to the start of a run of similar passages.

A 40-minute lecture takes about 4 to 6 minutes to transcribe on a 4-core machine with no GPU.

To repeat the scores, add the six lectures and run `python eval/run.py --set held-out`.

## What doesn't work well

- It only searches speech. What is written on the board or slides is ignored.
- The first result is wrong about a third of the time, so look at the top three.
- It searches one recording at a time.
- English only by default. Other languages need `--model small`, and the search model is still English.

## Tests

```
pip install -e ".[dev]"
pytest
```
