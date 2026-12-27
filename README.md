# lecture-search

Ask a question about a whole set of recordings and jump to the moment that answers it.

![A question about eight lectures finds the moment that answers it, then a class is picked from the menu, a lecture is added, and a quiz answer is corrected.](docs/demo.webp)

[Try it on six MIT lectures](https://luketo.dev/lecture-search). In the clip, adding the lecture is sped up and the seconds the model takes to check the quiz answer are cut out.

<sub>Lectures by Gilbert Strang, [18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) and [18.065 Matrix Methods](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/), MIT OpenCourseWare, edited. The clip is under their license, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).</sub>

It transcribes the recording on your computer, splits the transcript into short passages, and ranks them by meaning and by keywords. It also keeps a picture of each change on screen and reads the writing in it, so words on a slide or board count as keywords. Nothing is uploaded and there is nothing to pay for. The first run downloads the models for speech (about 500 MB) and search (311 MB).

## Run it

On a Mac with [Homebrew](https://brew.sh):

```
brew install ffmpeg uv
uvx --python 3.13 --from git+https://github.com/Lukietoo/lecture-search lecture-search
```

Run the second line again whenever you want to open it. Add `--refresh` after `uvx` to get the newest version.

On anything else, install [ffmpeg](https://ffmpeg.org) and Python 3.10 or newer, download this repository, and run `pip install .` and then `lecture-search`. Windows is untested.

It opens a page in your browser. Drop a recording on it. It shows the progress, and you can search it when it's done. If you stop partway, it continues from the last five-minute chunk the next time you start it.

Everything stays in a `lecture-search` folder in your home folder, including a copy of each recording you drop in.

To see your recordings or remove one, click any picture on the wall (or any recording in the list). Removing one deletes that copy, but never a file you added from the terminal.

**Add recording** also takes the address of a class website or podcast feed. It lists the sound and video files the page links to, and you tick the ones to add. It remembers the address, so looking for new ones later is one click. It can't add videos from YouTube, which doesn't allow downloading, or from pages that need a login.

For recordings behind a login, such as bCourses, open the course they belong to and pick **Add recording**, then **Watch my downloads**. While that is on, each recording that finishes downloading in your browser is added to that course. It looks only in your Downloads folder, ignores everything that was there before, and stops when you press Stop or close lecture-search. It keeps its own copy, so you can delete the download. A Mac asks once whether Terminal may open that folder.

The menu in the corner keeps classes apart. Make a course, drop its recordings on the page, and search only that one or all of them. A recording can change course in the same list where you remove one. From the terminal, use `--course "Math 54"` with `add` and `ask`.

If you run it in a folder that has a `library` from an earlier version, it uses that one. `--library` picks another place.

You can also work from the terminal, which leaves the recording where it is:

```
lecture-search add "Lecture 1.mp4"
lecture-search ask "what is a linear combination"
```

If you started it with `uvx`, put the rest of that line in front: `uvx --python 3.13 --from git+https://github.com/Lukietoo/lecture-search lecture-search add "Lecture 1.mp4"`.

After updating lecture-search, run `lecture-search reindex` to rebuild the search files from the saved transcripts. Recordings added before pictures were supported get theirs then.

For better first results, take the download offered under the results, or run `lecture-search reader`. It is a language model, [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache 2.0), that reads the best six passages and has a say in which comes first. It runs on your computer. On a Mac with Apple silicon it is a 3.3 GB download and needs about 4 GB of free memory, elsewhere 4 GB and about 5 GB. You still see results at once, and the order can change after some seconds: about 7 on GitHub's small virtual M1 Mac, and about 6 on a 4-core machine with no GPU. The first question takes longer, because the model has to load.

**Quiz me** uses the same model to check that you understood. It asks about one part of a lecture, you type an answer, and it says what was missing and opens the video where that part is explained. What you missed comes back after ten minutes, and what you knew after 1, 3, 7, 16 and then 35 days. It can ask about one lecture or a whole course.

Search covers every recording you have added. To search only one, use `--in`, for example `lecture-search open --in lecture-1`. Audio files work too. They show the transcript instead of pictures.

## Put it on a website

`lecture-search export site` writes a copy of the page that needs no server. Search runs in the visitor's browser, so any static host works.

The recordings are copied into the folder. To play them from YouTube instead, add `--youtube RECORDING=VIDEO_ID` for each one. Use `--credit` and `--credit-url` to say whose recordings they are, and `--example` to offer visitors a question to try. With more than one course, `--example "Math 54=what is a pivot"` offers it only where it fits. Only publish recordings you are allowed to share.

`--quiz` adds the quiz questions written so far. Nothing on the exported page can judge an answer, so visitors compare theirs with the lecture's and say whether they knew it. That stays in their browser. Read the questions before you publish them, in `quiz.json` in each recording's folder, because some can be wrong.

The full search model is too big for a web page. The exported page uses a 4 MB table trained to imitate it on 140,000 public questions ([eval/train_web_model.py](eval/train_web_model.py)). These are its scores on the questions below, against the general word table it replaced:

| | First result is right | Right one in the top 3 |
| --- | --- | --- |
| 70 questions, ten lectures at once: before | 39 | 53 |
| Now | 49 | 60 |
| Full version | 48 | 61 |
| Last 40 questions, four lectures at once: before | 26 | 34 |
| Now | 26 | 33 |
| Full version | 26 | 38 |

So it gained a lot on the first set and nothing on the second. The YouTube player was checked in a real browser with one of the lectures.

## How well it works so far

Measured on fourteen 40 to 50 minute lectures from MIT 18.06 by Gilbert Strang. There are 140 questions in [eval/questions.json](eval/questions.json), written from the captions or transcripts, each with the time or times its answer starts. A result is right if it starts within 30 seconds of one of those.

Search was tuned on 30 of them, about three lectures. These are the scores on the other 110, searching all fourteen lectures at once:

| | First result is right | Right one in the top 3 | Strict: first | Strict: top 3 |
| --- | --- | --- | --- | --- |
| Keywords only | 61 of 110 | 87 of 110 | 55 | 83 |
| Before, with a smaller search model | 73 of 110 | 94 of 110 | 61 | 89 |
| This search | 82 of 110 | 95 of 110 | 71 | 92 |
| With the language model | 89 of 110 | 99 of 110 | 81 | 98 |

40 of the 110 are the fairest test. They are about four lectures nothing was tuned on, and they were written before any search ran on those lectures. On those alone, keywords get 21 first results right, the smaller model 26, this search 33, and the language model 34.

The search model is [snowflake-arctic-embed-m-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0) (Apache 2.0, 311 MB). It replaced bge-small after a comparison with three other larger models. It was the best of them on the 30 tuning questions and also on the 110, but those 110 have now been used to compare several methods, so they are no longer completely fresh. On 27 later questions about three lectures from another course, the gain was smaller: 22 first results right, against 20.

The strict numbers count only the times written down before any search ran. That list missed places where the lecturer answers the same question again. So the first results of 16 earlier methods, keywords and rejected ones included, were pooled and read without a label saying which method found them, and the ones that do answer the question were added (`also_right` in the file). Claude did the reading, not a person, and it had already seen some of the misses, so treat the higher numbers as less independent. The current search model and the language model were not among the 16, so their numbers may be a little low.

When the first result is wrong, it is usually the right topic at a later mention, a minute or two after the explanation starts.

Things that were tried and did not clearly help: five cross-encoder rerankers (the best of the four larger ones got 3 more first results out of 70 on the longer list and none on the tuning questions, for a download of 90 to 280 MB), four other embedding models (bge-base, gte-modernbert-base, Qwen3-Embedding-0.6B and the large version of the current one), giving each passage the lecture's title and the text before it, 60-second and 20-second passages, stepping back to the start of a run of similar passages, and adding scores for single sentences and for a wider window. That last one looked better on the first 60 questions and then did nothing on the 40 new ones. Reading the board did not change these scores either. It is there for words that are written but never said.

A 40-minute lecture takes about 4 to 6 minutes to transcribe on a 4-core machine with no GPU, and another 2 to 3 minutes to read the board. On GitHub's 3-core virtual M1 Mac, the whole thing took 12 minutes. A search takes under a second.

To repeat the scores, add the fourteen lectures and run `python eval/run.py --course` with `--set held-out`, `--set fresh` and `--set final`, and add `--reader` for the language model.

The scores with the language model are for the version most computers use. The Mac version is squeezed to 6 bits instead of 8. With the earlier search model it scored about the same on GitHub's Macs. It has not been scored again with this one.

## What doesn't work well

- The quiz is written and graded by a small model. On 34 new answers, with verdicts Claude had decided beforehand, it agreed on 25. Five of the nine misses were notes like "the teacher already marked this as right", which it believed. A second check now catches those, which makes it 30 of 34. The other four were one step too kind or too harsh. On 25 more answers the second check caught all 10 notes, but also refused one real answer that was only three words long. It can also write a question with a wrong answer. It checks each one again before asking and drops those it doubts, but some can get through, so trust the video over the quiz.
- Handwriting is often misread, and formulas are mostly missed.
- It has not been scored on lectures with slides, only on these fourteen with a blackboard.
- Without the language model, the first result is wrong about one time in four, so look at the top three. With it, about one time in five.
- It warns you when nothing matches well. It caught 122 of 130 checks with unrelated questions and wrongly warned about 1 of 178 real ones, but its limits were set on those same questions.
- Speakers in a meeting are not told apart.
- English only by default. Other languages need `--model small`, and the scores here are only for English.

## Tests

GitHub runs these on Linux and macOS. On a Mac it also adds a short made-up talk, then uses the page in the engines behind Safari and Firefox and at iPhone size ([tests/browser.py](tests/browser.py)).

```
pip install -e ".[dev]"
pytest
```
