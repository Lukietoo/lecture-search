"""The recordings being served, and a queue that adds new ones in the background."""
import filecmp
import json
import queue
import re
import shutil
import threading
from pathlib import Path

from . import library, reader, webpage
from .downloads import Downloads
from .passages import sentences
from .tutor import Tutor

UPLOADS = "_recordings"  # inside the library; a recording's own folder never starts with "_"


def process(root, media, embedder, model="small.en", report=lambda step, at, total: None):
    """Transcribe a recording, read its pictures and make it searchable. Returns its folder."""
    from .transcribe import downloaded, transcribe
    partial = library.folder_for(root, media) / "partial.json"
    if not downloaded(model):
        report("Downloading the speech model (about 500 MB, only the first time)", 0, 0)
    words = transcribe(media, model, lambda at, total: report("Transcribing", at, total), partial)
    folder = library.add(root, media, words)
    partial.unlink(missing_ok=True)
    look(folder, media, report)
    library.index(folder, embedder)
    return folder


def look(folder, media, report):
    """Save pictures from the video and read the text in them."""
    from .frames import Reader, frame_size, save
    total = json.loads((folder / "transcript.json").read_text()).get("duration") or 0
    reader = Reader() if frame_size(media) else None
    save(media, folder, reader, lambda at: report("Reading the slides or board", at, total))


def plain(error):
    """One line for the page. The terminal version names files and ffmpeg's own errors."""
    text = str(error).strip() or type(error).__name__
    return "No sound could be read from this file" if text.startswith("Could not read audio") else text.splitlines()[0][:200].rstrip(".")


class Shelf:
    def __init__(self, recordings, embedder, root=None, process=process, downloads=None):
        self.embedder, self.root, self.process = embedder, root and Path(root), process
        self.recordings, self.jobs, self.lock = list(recordings), [], threading.Lock()
        self.tutors, self.asking = {}, threading.Lock()
        self.lines = {r["name"]: sentences(r["words"]) for r in recordings}
        self.waiting = queue.Queue()
        have = reader.find()
        self.reader = reader.Reader(have) if have else None
        self.downloads, self.course_for_downloads = Downloads(downloads or Path.home() / "Downloads", self.downloaded), ""
        if self.root:
            self.uploads = self.root / UPLOADS
            threading.Thread(target=self.work, daemon=True).start()
            self.pick_up()

    def pick_up(self):
        """Continue with recordings that were uploaded but not finished before the last stop."""
        if not self.uploads.is_dir():
            return
        for path in sorted(self.uploads.iterdir()):
            if path.suffix == ".part":
                path.unlink()  # an upload or download that was cut off
                folder = library.folder_for(self.root, path.with_suffix(""))
                if (folder / "source.txt").exists() and not (folder / "transcript.json").exists():
                    shutil.rmtree(folder)
            elif not (library.folder_for(self.root, path) / "vectors.npy").exists():
                self.start(path)

    def get_reader(self):
        """Download the optional model in the background, once."""
        with self.lock:
            if self.reader or any(j.get("reader") and not j["done"] and not j["error"] for j in self.jobs):
                return
            job = {"id": len(self.jobs), "title": "Better first results", "step": "Downloading", "at": 0, "total": reader.SIZE,
                   "done": False, "error": "", "share": True, "reader": True}
            self.jobs.append(job)

        def download():
            stop = threading.Event()

            def watch():
                while not stop.wait(1):
                    job["at"] = min(reader.on_disk(), reader.SIZE)
            threading.Thread(target=watch, daemon=True).start()
            try:
                self.reader = reader.Reader(reader.find(download=True))
                job["done"] = True
            except Exception as e:
                job["error"] = plain(e)
            finally:
                stop.set()
        threading.Thread(target=download, daemon=True).start()

    def find(self, name):
        return next((r for r in self.recordings if r["name"] == name), None)

    def course(self):
        return [{k: r[k] for k in ("name", "title", "course", "duration", "times", "tile", "columns")} for r in self.recordings]

    def place(self, name):
        """A free path for an upload. It never replaces another recording, even one with a similar name."""
        name = Path(name.replace("\\", "/")).name.strip().lstrip(".") or "recording"
        self.uploads.mkdir(parents=True, exist_ok=True)
        stem, suffix, n = Path(name).stem[:120], Path(name).suffix[:10], 1
        with self.lock:
            while True:
                path = self.uploads / f"{stem}{f' {n}' if n > 1 else ''}{suffix}"
                draft = path.with_name(path.name + ".part")
                folder = library.folder_for(self.root, path)
                taken = {library.folder_for(self.root, p.with_suffix("") if p.suffix == ".part" else p) for p in self.uploads.iterdir()}
                if not folder.exists() and folder not in taken:
                    draft.touch()
                    return path, draft
                n += 1

    def links(self, url):
        """The recordings a web page links to, and which of them are here already."""
        found, youtube = webpage.recordings(url)
        have = {p.read_text(encoding="utf-8") for p in self.root.glob("*/source.txt")}
        return {"recordings": [{**r, "have": r["url"] in have} for r in found], "youtube": youtube}

    def fetch(self, wanted, course=""):
        """Queue recordings from a web page: each is downloaded, then treated like an upload."""
        for r in wanted:
            path, draft = self.place(re.sub(r"\s*[/\\:]+\s*", " - ", r["title"]) + webpage.suffix(r["url"]))
            folder = library.folder_for(self.root, path)
            library.set_course(folder, course)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "source.txt").write_text(r["url"], encoding="utf-8")
            self.start(path, (r["url"], draft))

    def watch(self, on, course=""):
        """Add what is downloaded from now on to this course, until told to stop."""
        self.course_for_downloads = course.strip()
        self.downloads.start() if on else self.downloads.stop()

    def watching(self):
        return {"on": self.downloads.on, "folder": self.downloads.folder.name, "course": self.course_for_downloads, "error": self.downloads.error}

    def downloaded(self, file):
        """Queue our own copy of a finished download, unless the same recording is here already."""
        try:
            self.take(file)
        except OSError as e:
            self.jobs.append({"id": len(self.jobs), "title": file.stem, "step": "", "at": 0, "total": 0, "done": False, "error": plain(e)})

    def take(self, file):
        course = self.course_for_downloads
        size = file.stat().st_size
        copies = [p for p in self.uploads.iterdir() if p.stat().st_size == size] if self.uploads.is_dir() else []
        if any(filecmp.cmp(file, p, shallow=False) for p in copies):
            return
        path, draft = self.place(file.name)
        # Overwriting a hard-linked download would silently change the recording
        # under its existing transcript. Publish an independent copy only when complete.
        try:
            shutil.copyfile(file, draft)
            draft.replace(path)
        except OSError:
            draft.unlink(missing_ok=True)
            raise
        library.set_course(library.folder_for(self.root, path), course)
        self.start(path)

    def start(self, path, source=None):
        with self.lock:
            job = {"id": len(self.jobs), "title": path.stem, "step": "Waiting", "at": 0, "total": 0, "done": False, "error": ""}
            self.jobs.append(job)
        self.waiting.put((job, path, source))
        return job

    def tutor(self, recording):
        with self.lock:
            return self.tutors.setdefault(recording["name"], Tutor(recording))

    def quiz(self, course="", name=""):
        """The next question from one recording, or from a whole course: what is due first, then the least asked recording."""
        chosen = [r for r in library.in_course(self.recordings, course) if not name or r["name"] == name]
        with self.asking:  # two questions at once would write the same file
            order = sorted(chosen, key=lambda r: (-len(self.tutor(r).due()), self.tutor(r).progress()["asked"] / len(self.tutor(r).parts)))
            for r in order:
                question = self.tutor(r).next(self.reader)
                if question:
                    threading.Thread(target=self.write_ahead, args=[next((o for o in order if o is not r), r)], daemon=True).start()
                    return {"recording": r["name"], "key": question[0], "question": question[1], "progress": self.tutor(r).progress()}
        return {"question": None}

    def write_ahead(self, recording):
        """Have a question ready while this one is being answered. Half of them are thrown away, so it can take a few tries."""
        tutor = self.tutor(recording)
        for _ in range(6):
            with self.asking:  # let go in between, so checking an answer waits for one try at most
                if len(tutor.ready()) >= 2 or not recording["folder"].exists() or not tutor.write_one(self.reader):
                    return

    def answer(self, name, key, given):
        recording = self.find(name)
        with self.asking:
            tutor = self.tutor(recording)
            result = tutor.check(self.reader, key, given)
        return {**result, "progress": tutor.progress()}

    def move(self, name, course):
        """Put a recording in a course. A course is only a name its recordings share, so a new name makes a new one."""
        recording = self.find(name)
        recording["course"] = library.set_course(recording["folder"], course)

    def remove(self, name):
        """Forget a recording and delete what was made from it. A file added from the terminal stays where it is."""
        recording = self.find(name)
        self.recordings = [r for r in self.recordings if r is not recording]
        self.tutors.pop(name, None)
        media = Path(recording["media"])
        if media.parent == self.uploads.resolve():
            media.unlink(missing_ok=True)  # our copy; first, so a stop here can't bring the recording back
        shutil.rmtree(recording["folder"])

    def get(self, url, draft, path, job):
        """Download one recording. If that fails, leave nothing behind, so it can be picked again."""
        def report(at, total):
            job.update(step="Downloading", at=at, total=total, share=True)
        try:
            webpage.download(url, draft, report)
            draft.replace(path)
            return True
        except (OSError, ValueError) as e:
            job["error"] = plain(e)
            draft.unlink(missing_ok=True)
            shutil.rmtree(library.folder_for(self.root, path), ignore_errors=True)
            return False

    def work(self):
        while True:
            job, path, source = self.waiting.get()

            def report(step, at, total):
                job.update(step=step, at=at, total=total, share=False)
            try:
                report("Starting", 0, 0)
                if source and not self.get(*source, path, job):
                    continue
                folder = self.process(self.root, path, self.embedder, report=report)
                added = library.load_one(folder)
                self.lines[added["name"]] = sentences(added["words"])
                self.recordings = sorted([*self.recordings, added], key=lambda r: library.natural(r["name"]))
                job["done"] = True
            except Exception as e:  # nothing wrong with the recording, so keep it. `pick_up` tries again
                job["error"] = plain(e) + ". It will try again the next time you open lecture-search."
            except SystemExit as e:
                job["error"] = plain(e)
                folder = library.folder_for(self.root, path)
                if not (folder / "transcript.json").exists():  # this upload can't be used, so drop our copy of it
                    shutil.rmtree(folder, ignore_errors=True)
                    path.unlink(missing_ok=True)
