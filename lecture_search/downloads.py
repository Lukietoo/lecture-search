"""Notices recordings that finish downloading while the page is watching, such as lectures saved from bCourses."""
import threading
from pathlib import Path

from .webpage import KINDS

UNFINISHED = (".crdownload", ".part", ".download")  # what Chrome, Firefox and Safari add to a name until the file is complete


class Downloads:
    """Only files that arrive after `start` count. What was in the folder before is never touched."""

    def __init__(self, folder, found, every=2):
        self.folder, self.found, self.every = Path(folder), found, every
        self.error, self.stopped = "", threading.Event()
        self.stopped.set()

    @property
    def on(self):
        return not self.stopped.is_set()

    def start(self):
        if self.on:
            return
        self.error = ""
        try:
            self.known, self.growing = set(self.look()), {}
        except OSError as e:
            self.error = self.explain(e)
            return
        self.stopped = threading.Event()  # a new one, so a thread that is still stopping can't come back to life
        threading.Thread(target=self.run, args=[self.stopped], daemon=True).start()

    def stop(self):
        self.error = ""
        self.stopped.set()

    def explain(self, e):
        if isinstance(e, PermissionError):
            return (f"No permission to look in {self.folder.name}. On a Mac, allow Terminal in System Settings, "
                    "Privacy & Security, Files and Folders")
        return f"Can't look in {self.folder}"

    def look(self):
        """The recordings in the folder as {file number: (path, size)}. Renaming a file doesn't make it new."""
        seen = {}
        for path in self.folder.iterdir():
            if path.suffix.lower() in KINDS and not path.name.startswith("."):
                try:
                    if path.is_file() and not any(path.with_name(path.name + u).exists() for u in UNFINISHED):
                        info = path.stat()
                        seen[info.st_ino] = path, info.st_size
                except OSError:
                    pass  # renamed or deleted just now
        return seen

    def check(self):
        """Report the new files that have kept their size since the last check."""
        now = self.look()
        self.known &= set(now)  # the system can reuse the number of a deleted file
        for number, (path, size) in now.items():
            if number not in self.known and size and self.growing.get(number, (None, None))[1] == size:
                self.known.add(number)
                self.found(path)
        self.growing = now

    def run(self, stopped):
        while not stopped.wait(self.every):
            try:
                self.check()
            except OSError as e:
                self.error = self.explain(e)
                stopped.set()
