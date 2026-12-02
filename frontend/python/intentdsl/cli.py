"""Command-line entrypoints for installed IntentDSL packages."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import doctor, layout, library_path, manual, setup, skills


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="intentdsl", description="IntentDSL runtime diagnostics and offline manual")
    parser.add_argument("--library", default=None, help="Explicit path to libintentdsl.so")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Probe installed library, external toolchains, and devices")
    p_doc.add_argument("--backend", default=None, help="Probe a single backend exit")

    p_set = sub.add_parser("setup", help="Verify packaged assets and print environment setup guidance")
    p_set.add_argument("--backend", default=None, help="Check setup for a single backend exit")

    sub.add_parser("layout", help="Print the compiled product layout and active configuration")
    sub.add_parser("skills", help="List or print manifest-verified product skills")

    p_man = sub.add_parser("manual", help="Read the packaged offline manual")
    p_man.add_argument("topic", nargs="?", default=None, help="Optional topic: install | language | model | components")
    p_man.add_argument("--lang", choices=["zh", "en"], default="zh", help="Manual language (default: zh)")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        print(json.dumps(doctor(backend=args.backend, library=args.library), indent=2, ensure_ascii=False))
    elif args.command == "setup":
        print(json.dumps(setup(backend=args.backend, library=args.library), indent=2, ensure_ascii=False))
    elif args.command == "layout":
        print(json.dumps(layout(library=args.library), indent=2, ensure_ascii=False))
    elif args.command == "skills":
        print(json.dumps(skills(library=args.library), indent=2, ensure_ascii=False))
    elif args.command == "manual":
        print(manual(args.topic, lang=args.lang))
    return 0


def compile_main() -> None:
    if sys.argv[1:] in (["--help"], ["-h"]):
        parser = argparse.ArgumentParser(
            prog="intentdsl-compile",
            description="Compile IntentDSL input or inspect the native compiler.",
        )
        parser.add_argument("--layout", "--inspect", action="store_true", help="print the compiler layout")
        parser.add_argument("--doctor", action="store_true", help="probe compiler components")
        parser.add_argument("--exit", metavar="NAME", help="target exit")
        parser.add_argument("--after", metavar="STAGE", help="stage that produced the input")
        parser.add_argument("--through", metavar="STAGE", help="last stage to run")
        parser.add_argument("--text", action="store_true", help="emit textual IR")
        parser.add_argument("--explain", action="store_true", help="write compilation events on stderr")
        parser.add_argument("--root-sha256", metavar="DIGEST", help="identify the source root in a trace")
        parser.add_argument("--configuration", metavar="JSON", help="native compiler configuration")
        parser.add_argument("--input", metavar="FILE", help="read input from this file (default: stdin)")
        parser.add_argument("--output", metavar="FILE", help="write output to this file (default: stdout)")
        parser.print_help()
        return
    lib = library_path()
    candidates = [
        lib.parent.parent / "bin" / "intentdsl-compile",
        Path(sys.prefix) / "bin" / "intentdsl-compile",
    ]
    wrapper = Path(sys.argv[0]).resolve()
    exe = next((c for c in candidates if c.is_file() and c.resolve() != wrapper and os.access(c, os.X_OK)), None)
    if exe is None:
        raise FileNotFoundError("bundled intentdsl-compile binary not found")
    env = dict(os.environ)
    ld = str(lib.parent)
    env["LD_LIBRARY_PATH"] = f"{ld}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ld
    os.execve(str(exe), [str(exe), *sys.argv[1:]], env)


if __name__ == "__main__":
    raise SystemExit(main())
