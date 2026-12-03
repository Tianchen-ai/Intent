"""Python source spans used by the AST frontend and native MLIR diagnostics."""

import ast
import inspect
import re
from unicodedata import combining, east_asian_width
from contextlib import contextmanager
from dataclasses import dataclass
from textwrap import dedent


class AuthorError(ValueError):
    """A compiler diagnostic with the author's source excerpt."""


class AuthorTypeError(TypeError):
    """An invalid Python argument or operand with the author's source excerpt."""


@dataclass(frozen=True)
class Source:
    filename: str
    first_line: int
    lines: tuple
    indent: int = 0

    @classmethod
    def capture(cls, fn):
        lines, start = inspect.getsourcelines(fn)
        original = "".join(lines)
        text = dedent(original)
        # The decorator or def is the first nonblank line, including for a
        # nested kernel. AST columns count UTF-8 bytes after dedenting.
        indent = len(lines[0].encode()) - len(
            text.splitlines(keepends=True)[0].encode()
        )
        filename = inspect.getsourcefile(fn) or fn.__code__.co_filename
        return cls(filename, start, tuple(original.splitlines()), indent), text

    @classmethod
    def string(cls, text):
        return cls("<string>", 1, tuple(text.splitlines()))

    def at(self, node, name):
        return Location(
            self,
            name,
            self.first_line + node.lineno - 1,
            self.indent + node.col_offset + 1,
        )

    def parse(self, text):
        try:
            return ast.parse(text, filename=self.filename)
        except SyntaxError as exc:
            line = min(max(exc.lineno or 1, 1), len(self.lines) or 1)
            loc = Location(
                self,
                "<module>",
                self.first_line + line - 1,
                self.indent + max(1, exc.offset or 1),
            )
            raise AuthorError(f"{exc.msg}\n{loc.excerpt()}") from exc


@dataclass(frozen=True)
class Location:
    source: Source
    name: str
    line: int
    col: int

    def mlir(self):
        path = self.source.filename.encode("utf-8")
        escaped = "".join(
            chr(c) if 32 <= c < 127 and c not in (34, 92) else f"\\{c:02X}"
            for c in path
        )
        return f'"{escaped}":{self.line}:{self.col}'

    def excerpt(self):
        line = (
            self.source.lines[self.line - self.source.first_line]
            if self.source.lines
            else ""
        )
        prefix = line.encode()[: self.col - 1].decode(errors="ignore")
        width = sum(
            0 if combining(c) else 2 if east_asian_width(c) in ("W", "F") else 1
            for c in prefix.expandtabs()
        )
        return (
            f"{self.source.filename}:{self.line}:{self.col} in {self.name}\n"
            f"    {line.expandtabs()}\n    {' ' * width}^"
        )


@contextmanager
def diagnose(location, callers=()):
    if location is None:
        yield
        return
    try:
        yield
    except (AuthorError, AuthorTypeError):
        raise
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        message = str(exc)
        if isinstance(exc, KeyError):
            message = f"unknown name, field or operation {exc}"
        frames = [location, *reversed(callers)]
        error_type = AuthorTypeError if isinstance(exc, TypeError) else AuthorError
        raise error_type("\n".join([message, *(p.excerpt() for p in frames)])) from exc


# Decode hexadecimal escapes after locating the closing quote. Giving an
# escape two possible token lengths makes a failed match backtrack over all
# escaped bytes in a printed operation.
_FILE_POS = re.compile(r'"((?:\\.|[^"\\])*)":(\d+):(\d+)')


def _unquote_path(path):
    def decode(match):
        return bytes.fromhex(match[1].decode()) if match[1] else match[2]

    return re.sub(rb'\\(?:([0-9a-fA-F]{2})|(["\\]))', decode, path.encode()).decode(
        errors="replace"
    )


def native_error(exc, definition, declaration):
    sources = []

    def visit(owner):
        source = getattr(owner, "origin", None)
        if source is None or any(item[0] is source for item in sources):
            return
        name = owner.name if hasattr(owner, "name") else owner.node.name
        sources.append((source, name))
        captures = getattr(owner, "symbols", ()) or getattr(owner, "captures", ())
        for item in dict(captures).values():
            if hasattr(item, "origin"):
                visit(item)

    visit(definition)
    if not sources:
        sources.append((declaration.source, declaration.name))
    frames = []
    for path, line, col in _FILE_POS.findall(str(exc)):
        line, col = int(line), int(col)
        path = _unquote_path(path)
        for src, name in sources:
            if path == src.filename and src.first_line <= line < src.first_line + len(
                src.lines
            ):
                loc = Location(src, name, line, col)
                if loc not in frames:
                    frames.append(loc)
                break
    if not frames:
        return AuthorError(f"{exc}\nwhile compiling {declaration.excerpt()}")
    return AuthorError("\n".join([str(exc), *(p.excerpt() for p in frames)]))
