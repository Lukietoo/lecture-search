"""lecture-search add VIDEO | ask QUESTION | open | export FOLDER"""
import argparse
import json
from pathlib import Path

from . import library
from .search import Embedder, search


def clock(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60}:{s % 60:02}"


def look(folder, media):
    """Save pictures from the video and read the text in them."""
    from .frames import Reader, frame_size, save
    video = frame_size(media)
    if video:
        print("\nReading the slides or board")
    save(media, folder, Reader() if video else None, lambda at: print(f"\r{clock(at)}", end="", flush=True))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lecture-search", description=__doc__)
    parser.add_argument("--library", default="library", help="folder for transcripts (default: ./library)")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="transcribe a recording and make it searchable")
    add.add_argument("media", type=Path)
    add.add_argument("--model", default="small.en", help="Whisper model (default: small.en)")
    commands.add_parser("reindex", help="rebuild search after an update, without transcribing again")
    ask = commands.add_parser("ask", help="search from the terminal")
    ask.add_argument("question")
    ask.add_argument("--in", dest="name")
    view = commands.add_parser("open", help="search in the browser")
    view.add_argument("--in", dest="name")
    view.add_argument("--port", type=int, default=8000)
    web = commands.add_parser("export", help="write a copy of the page that needs no server")
    web.add_argument("folder", type=Path)
    web.add_argument("--in", dest="name")
    web.add_argument("--youtube", action="append", default=[], metavar="RECORDING=VIDEO_ID",
                     help="play this recording from YouTube instead of copying it")
    web.add_argument("--credit", default="", help="who made the recordings, shown at the bottom of the page")
    web.add_argument("--credit-url", default="", help="where the credit links to")
    web.add_argument("--example", action="append", default=[], help="a question to offer visitors, can be repeated")
    args = parser.parse_args(argv)

    if args.command == "add":
        if not args.media.is_file():
            raise SystemExit(f"No such file: {args.media}")
        from .transcribe import transcribe
        partial = library.folder_for(args.library, args.media) / "partial.json"
        words = transcribe(args.media, args.model,
                           lambda at, total: print(f"\r{clock(at)} of {clock(total)}", end="", flush=True),
                           partial)
        folder = library.add(args.library, args.media, words)
        partial.unlink(missing_ok=True)
        look(folder, args.media)
        library.index(folder, Embedder())
        print(f"\nAdded {folder.name}")
        return
    if args.command == "reindex":
        embedder = Embedder()
        for transcript in sorted(Path(args.library).glob("*/transcript.json")):
            media = Path(json.loads(transcript.read_text())["media"])
            if media.is_file() and not (transcript.parent / "frames.json").exists():
                look(transcript.parent, media)
            library.index(transcript.parent, embedder)
            print(f"Indexed {transcript.parent.name}")
        return
    recordings = library.load(args.library, args.name)
    if args.command == "export":
        from .export import WordTable, export
        if not all("=" in pair for pair in args.youtube):
            raise SystemExit("Write --youtube as RECORDING=VIDEO_ID")
        export(recordings, args.folder, WordTable(), dict(pair.split("=", 1) for pair in args.youtube),
               args.credit, args.credit_url, args.example)
        print(f"Wrote {args.folder}. Put it on any web host, or try it with: npx serve {args.folder}")
        return
    if args.command == "ask":
        titles = {r["name"]: r["title"] for r in recordings}
        results = search(args.question, recordings, Embedder(), top=3)
        if not results or results[0]["weak"]:
            print("No close match." + (" The nearest moments:" if results else ""))
        for r in results:
            print(f"{titles[r['recording']]}, {clock(r['start'])}\n    {r['text'][:160]}")
        return
    from .server import make_server
    server = make_server(recordings, Embedder(), args.port)
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
