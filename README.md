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

If you have added more than one recording, choose one with `--in`, for example `lecture-search open --in lecture-1`.

## How well it works so far

Tried on one 40-minute lecture, MIT 18.06 Lecture 1 by Gilbert Strang. Transcribing it took 4 minutes 23 seconds on a 4-core machine with no GPU.

There are 16 questions, written from the lecture's captions, each with the time its answer starts. A result counts if it starts within 30 seconds of that.

| | First result is right | Right one in the top 3 |
| --- | --- | --- |
| Keywords only | 10 of 16 | 12 of 16 |
| Keywords and meaning | 10 of 16 | 13 of 16 |

So searching by meaning barely helps yet, and 16 questions about one lecture is too few to be sure either way. A bigger test set comes next.

## What doesn't work well

- It only searches speech. What is written on the board or slides is ignored.
- It can land on a mention instead of the explanation. "What is the row picture" goes to the outline at 1:21, not to the explanation at 4:24.
- It searches one recording at a time.
- English only by default. Other languages need `--model small`, and the search model is still English.

## Tests

```
pip install -e ".[dev]"
pytest
```
