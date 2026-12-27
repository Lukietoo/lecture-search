"""lecture-search | add VIDEO | ask QUESTION | open | export FOLDER

With no command it opens the page.
"""
import argparse
import json
import shutil
import sys
import threading
import webbrowser
from pathlib import Path

from . import library, reader
from .search import SIZE, Embedder, search
from .shelf import look, process


def clock(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60}:{s % 60:02}"


def report(step, at, total, seen=[""]):
    """Show progress on one line per step."""
    if step != seen[0]:
        print(f"\n{step}")
        seen[0] = step
    print(f"\r{clock(at)} of {clock(total)}", end="", flush=True)


def default_library():
    """./library if there is one, else one place for everything, so it doesn't matter where you run this."""
    here = Path("library")
    return here if library.names(here) else Path.home() / "lecture-search"


def serve(shelf, port):
    """A server on this port, or on the next free one."""
    from .server import make_server
    for p in range(port, port + 20):
        try:
            return make_server(shelf, p), p
        except OSError:
            continue
    raise SystemExit(f"Ports {port} to {port + 19} are all in use. Pick another with --port")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lecture-search", description=__doc__)
    parser.add_argument("--library", type=Path, help="folder for transcripts (default: ./library if there is one, else ~/lecture-search)")
    commands = parser.add_subparsers(dest="command")
    add = commands.add_parser("add", help="transcribe a recording and make it searchable")
    add.add_argument("media", type=Path)
    add.add_argument("--model", default="small.en", help="Whisper model (default: small.en)")
    add.add_argument("--course", help="put it in this course, for example \"Math 54\"")
    commands.add_parser("reader", help=f"download a {reader.SIZE / 1e9:.0f} GB language model that gets the first result right more often")
    commands.add_parser("reindex", help="rebuild search after an update, without transcribing again")
    ask = commands.add_parser("ask", help="search from the terminal")
    ask.add_argument("question")
    ask.add_argument("--in", dest="name")
    ask.add_argument("--course", default="", help="search only this course")
    view = commands.add_parser("open", help="search in the browser")
    view.add_argument("--in", dest="name")
    view.add_argument("--port", type=int, default=8000)
    view.add_argument("--no-browser", action="store_true", help="only print the address")
    web = commands.add_parser("export", help="write a copy of the page that needs no server")
    web.add_argument("folder", type=Path)
    web.add_argument("--in", dest="name")
    web.add_argument("--youtube", action="append", default=[], metavar="RECORDING=VIDEO_ID",
                     help="play this recording from YouTube instead of copying it")
    web.add_argument("--credit", default="", help="who made the recordings, shown at the bottom of the page")
    web.add_argument("--credit-url", default="", help="where the credit links to")
    web.add_argument("--example", action="append", default=[], metavar="[COURSE=]QUESTION",
                     help="a question to offer visitors, can be repeated")
    web.add_argument("--quiz", action="store_true", help="include the quiz questions written so far. Read them first: some can be wrong")
    args = parser.parse_args(argv)
    if not args.command:
        args = parser.parse_args([*(sys.argv[1:] if argv is None else argv), "open"])
    args.library = args.library or default_library()
    if args.command in ("add", "open") and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise SystemExit("ffmpeg is not installed. On a Mac: brew install ffmpeg")

    if args.command == "reader":
        print(f"The model is in {reader.find(download=True)}")
        return
    if args.command == "add":
        if not args.media.is_file():
            raise SystemExit(f"No such file: {args.media}")
        folder = process(args.library, args.media, Embedder(), args.model, report)
        if args.course is not None:
            library.set_course(folder, args.course)
        print(f"\nAdded {folder.name}")
        return
    if args.command == "reindex":
        embedder = Embedder()
        for transcript in sorted(Path(args.library).glob("*/transcript.json")):
            media = Path(json.loads(transcript.read_text())["media"])
            if media.is_file() and not (transcript.parent / "frames.json").exists():
                look(transcript.parent, media, report)
            library.index(transcript.parent, embedder)
            print(f"Indexed {transcript.parent.name}")
        return
    library.refresh(args.library, SIZE, Embedder)
    if args.command == "open" and not args.name and not library.names(args.library):
        recordings = []
    else:
        recordings = library.load(args.library, args.name)
    if args.command == "export":
        from .export import export
        from .wordtable import QuestionTable
        if not all("=" in pair for pair in args.youtube):
            raise SystemExit("Write --youtube as RECORDING=VIDEO_ID")
        export(recordings, args.folder, QuestionTable(), dict(pair.split("=", 1) for pair in args.youtube),
               args.credit, args.credit_url, args.example, args.quiz)
        print(f"Wrote {args.folder}. Put it on any web host, or try it with: npx serve {args.folder}")
        return
    if args.command == "ask":
        if args.course:
            courses = sorted({r["course"] for r in recordings} - {""}, key=library.natural)
            recordings = library.in_course(recordings, args.course)
            if not recordings:
                raise SystemExit(f"No course called {args.course}. Found: {', '.join(courses) or 'none'}")
        titles = {r["name"]: r["title"] for r in recordings}
        have = reader.find()
        results = search(args.question, recordings, Embedder(), top=3, reader=have and reader.Reader(have))
        if not results or results[0]["weak"]:
            print("No close match." + (" The nearest moments:" if results else ""))
        for r in results:
            print(f"{titles[r['recording']]}, {clock(r['start'])}\n    {r['text'][:160]}")
        return
    from .shelf import Shelf
    server, port = serve(Shelf(recordings, Embedder(), args.library), args.port)
    address = f"http://127.0.0.1:{port}"
    print(f"Open {address}  (Ctrl+C to stop)\nRecordings are kept in {args.library.resolve()}")
    if not args.no_browser:
        threading.Timer(.3, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
