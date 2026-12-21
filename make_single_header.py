#!/usr/bin/env python3
"""Inline project headers once and keep system includes intact."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INCLUDE = re.compile(r'#\s*include\s*[<"]([^>"]+)[>"]')
ONCE = re.compile(r'#\s*pragma\s+once\b')


def process_file(source):
    seen = set()

    def visit(path):
        if path in seen:
            return
        seen.add(path)
        # Never bake the checkout directory into a distributed header.
        name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        yield f"//BEGIN_FILE_INCLUDE: {name}\n"
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if ONCE.match(line):
                    continue
                match = INCLUDE.match(line)
                if match:
                    for directory in (path.parent, ROOT / "include"):
                        candidate = directory / match[1]
                        if candidate.is_file():
                            yield from visit(candidate.resolve())
                            break
                    else:
                        yield line.rstrip("\n") + "\n"
                else:
                    yield line.rstrip("\n") + "\n"
        yield f"//END_FILE_INCLUDE: {name}\n"

    # URL includes on Godbolt need a guard instead of pragma once.
    return ("#ifndef MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_\n"
            "#define MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_\n"
            + "".join(visit(Path(source).resolve()))
            + "#endif // MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_\n")


if __name__ == "__main__":
    sys.stdout.write(process_file(sys.argv[1]))
