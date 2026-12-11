import re
from pathlib import Path
from typing import Iterator

from app.models import Chunk

HEADING = re.compile(r"^\d+(\.\d+)*\s+[A-Z][A-Za-z ,\-]{2,60}$")
NUM_ONLY = re.compile(r"^\d+(\.\d+)*$")
TITLE_ONLY = re.compile(r"^[A-Z][A-Za-z ,\-]{2,60}$")


def _top_level(section: str) -> int:
    first = section.split()[0]
    return int(first.split(".")[0]) if first[0].isdigit() else 0


def split_sections(text: str) -> list[tuple[str, str]]:
    idx = text.rfind("References")
    if idx > 0:
        text = text[:idx]

    lines = [l.strip() for l in text.split("\n") if l.strip()]

    sections = []
    current_section = "Unknown"
    current_lines = []

    i = 0
    while i < len(lines):
        line = lines[i]
        heading = None

        if HEADING.match(line):
            heading = line
        elif (
            NUM_ONLY.match(line)
            and i + 1 < len(lines)
            and TITLE_ONLY.match(lines[i + 1])
        ):
            heading = f"{line} {lines[i + 1]}"
            i += 1

        if heading:
            parts = heading.split()[0].split(".")
            top = int(parts[0])
            cur = _top_level(current_section)
            if len(parts) == 1:
                bad = top != cur + 1
            else:
                bad = top not in (cur, cur + 1) or int(parts[1]) == 0
            if bad:
                heading = None
                if NUM_ONLY.match(line):
                    i -= 1

        if heading:
            if current_lines:
                sections.append((current_section, " ".join(current_lines)))
            current_section = heading
            current_lines = []
        else:
            current_lines.append(line)

        i += 1

    if current_lines:
        sections.append((current_section, " ".join(current_lines)))

    return sections


def make_chunks(
    arxiv_id: str,
    sections: list[tuple[str, str]],
    size: int = 200,
    overlap: int = 50,
) -> list[Chunk]:
    chunks = []
    step = size - overlap

    for name, body in sections:
        words = body.split()
        if len(words) < 20:
            continue

        for start in range(0, len(words), step):
            piece = words[start : start + size]
            numeric = sum(any(ch.isdigit() for ch in w) for w in piece)
            if numeric / len(piece) < 0.3 and "@" not in " ".join(piece):
                chunks.append(
                    Chunk(arxiv_id=arxiv_id, section=name, text=" ".join(piece))
                )
            if start + size >= len(words):
                break

    return chunks


def iter_sections(txt_path: Path) -> Iterator[tuple[str, str]]:
    """Read cached paper text line-by-line and yield one section at a time."""
    current_section = "Unknown"
    current_lines: list[str] = []
    pending_line: str | None = None

    with txt_path.open("r", encoding="utf-8") as file:
        while True:
            raw_line = pending_line if pending_line is not None else file.readline()
            pending_line = None
            if not raw_line:
                break

            line = raw_line.strip()
            if not line:
                continue

            # Do not include the bibliography in retrieval candidates.
            if re.match(r"^(?:\d+(?:\.\d+)*\s+)?references\b", line, re.I):
                break

            heading = line if HEADING.match(line) else None
            numeric_heading = False
            if heading is None and NUM_ONLY.match(line):
                next_line = file.readline()
                if next_line and TITLE_ONLY.match(next_line.strip()):
                    heading = f"{line} {next_line.strip()}"
                    numeric_heading = True
                else:
                    pending_line = next_line or None

            if heading:
                parts = heading.split()[0].split(".")
                top = int(parts[0])
                current_top = _top_level(current_section)
                if len(parts) == 1:
                    bad = top != current_top + 1
                else:
                    bad = top not in (current_top, current_top + 1) or int(parts[1]) == 0

                if bad:
                    # The old parser treated malformed numbered headings as body text.
                    if numeric_heading:
                        title = heading[len(line):].strip()
                        pending_line = title + "\n"
                    heading = None

            if heading:
                if current_lines:
                    section_text = " ".join(current_lines)
                    current_lines.clear()
                    yield current_section, section_text
                current_section = heading
            else:
                current_lines.append(line)

    if current_lines:
        yield current_section, " ".join(current_lines)


def _iter_section_chunks(
    arxiv_id: str,
    section: str,
    text: str,
    size: int,
    overlap: int,
) -> Iterator[Chunk]:
    """Yield bounded-size word windows without building a section-wide word list."""
    step = size - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than chunk size")

    window: list[str] = []
    emitted = False
    has_tail_after_full_chunk = False

    def build_chunk(words: list[str]) -> Chunk | None:
        if not words:
            return None
        numeric = sum(any(char.isdigit() for char in word) for word in words)
        chunk_text = " ".join(words)
        if numeric / len(words) < 0.3 and "@" not in chunk_text:
            return Chunk(arxiv_id=arxiv_id, section=section, text=chunk_text)
        return None

    for match in re.finditer(r"\S+", text):
        window.append(match.group())
        if emitted:
            has_tail_after_full_chunk = True

        if len(window) == size:
            chunk = build_chunk(window)
            if chunk is not None:
                yield chunk
            del window[:step]
            emitted = True
            has_tail_after_full_chunk = False

    if (not emitted and len(window) >= 20) or (
        emitted and has_tail_after_full_chunk and len(window) >= 20
    ):
        chunk = build_chunk(window)
        if chunk is not None:
            yield chunk


def iter_chunks(
    arxiv_id: str,
    txt_path: Path,
    size: int = 200,
    overlap: int = 50,
) -> Iterator[Chunk]:
    """Yield chunks from a cached text file, retaining only one section at a time."""
    for section, text in iter_sections(txt_path):
        yield from _iter_section_chunks(arxiv_id, section, text, size, overlap)
