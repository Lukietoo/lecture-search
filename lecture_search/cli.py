"""lecture-search add VIDEO | ask QUESTION | open"""
import argparse
from pathlib import Path

from . import library
from .search import Embedder, search


def clock(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60}:{s % 60:02}"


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
    args = parser.parse_args(argv)

    if args.command == "add":
        if not args.media.is_file():
            raise SystemExit(f"No such file: {args.media}")
        from .transcribe import transcribe
        partial = library.folder_for(args.library, args.media) / "partial.json"
        words = transcribe(args.media, args.model,
                           lambda at, total: print(f"\r{clock(at)} of {clock(total)}", end="", flush=True),
                           partial)
        folder = library.add(args.library, args.media, words, Embedder())
        partial.unlink(missing_ok=True)
        print(f"\nAdded {folder.name}")
        return
    if args.command == "reindex":
        embedder = Embedder()
        for transcript in sorted(Path(args.library).glob("*/transcript.json")):
            library.index(transcript.parent, embedder)
            print(f"Indexed {transcript.parent.name}")
        return
    recording = library.load(args.library, args.name)
    if args.command == "ask":
        for r in search(args.question, recording["passages"], recording["vectors"], Embedder(), top=3):
            print(f"{clock(r['start'])}  {r['text'][:160]}")
        return
    from .server import make_server
    server = make_server(recording, Embedder(), args.port)
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
