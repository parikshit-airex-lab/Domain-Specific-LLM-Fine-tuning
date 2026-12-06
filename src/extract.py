"""
extract.py -- turn the GF180MCU design-rule manual into clean text chunks.

What it does
  1. Sparse-clones only the docs/ folder of google/gf180mcu-pdk (skipped if the
     clone already exists).
  2. Parses every .rst page under docs/physical_verification/design_manual/:
       - prose (paragraphs, notes, admonitions, math) is stripped of RST markup
         and cut on paragraph boundaries into "section" chunks;
       - each `.. csv-table:: :file:` the page references is read from
         tables_clear/. In rule tables (first column = rule number such as
         DN.2a) every base rule becomes one chunk (DN.2a + DN.2b -> DN.2);
         other tables (layer maps, current densities, ...) are packed into
         row groups;
       - RST grid tables (+---+---+), if any, are flattened to "a | b" rows.
  3. Writes one JSON line per chunk.

Inputs   configs/paths.yaml, configs/extract.yaml, the cloned docs
Outputs  data/processed/chunks.jsonl  -- {id, layer, source, text} per line

Run      python src/extract.py
"""

# --- Server safety: set these BEFORE anything can import torch. -------------
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # count GPUs like nvidia-smi
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")        # 0 = RTX A6000
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

import torch  # noqa: E402  (imported only for the GPU guard)

if not torch.cuda.is_available():
    raise SystemExit("CUDA not available; expected the NVIDIA RTX A6000")
print(f"GPU: {torch.cuda.get_device_name(0)}")
if torch.cuda.get_device_name(0) != "NVIDIA RTX A6000":
    raise SystemExit(f"refusing to run on {torch.cuda.get_device_name(0)!r}")
# ----------------------------------------------------------------------------

import csv  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402

import yaml  # noqa: E402

random.seed(42)  # nothing here is random; fixed anyway for consistency

PATHS = yaml.safe_load(open(ROOT / "configs/paths.yaml", encoding="utf-8"))
CFG = yaml.safe_load(open(ROOT / "configs/extract.yaml", encoding="utf-8"))
RULE_ID = re.compile(CFG["rule_id_regex"])
RULE_BASE = re.compile(CFG["rule_base_regex"])


# =============================================================================
# 1. Sparse clone
# =============================================================================
def sparse_clone():
    """Clone only the docs/ folder (blob-less, depth 1). No-op if present."""
    repo = ROOT / PATHS["repo_dir"]
    if (repo / ".git").exists():
        print(f"repo already cloned at {repo.relative_to(ROOT)}")
    else:
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                        "--sparse", PATHS["repo_url"], str(repo)], check=True)
    # Idempotent: (re)select the folders we want checked out.
    subprocess.run(["git", "sparse-checkout", "set", *PATHS["sparse_paths"]],
                   cwd=repo, check=True)


# =============================================================================
# 2. RST cleaning
# =============================================================================
# Any repeated punctuation character can underline an RST heading (= - ~ . ...).
HEADING_UNDERLINE = re.compile(r"^([!-/:-@\[-`{-~])\1{2,}\s*$")
DIRECTIVE = re.compile(r"^(\s*)\.\.\s+([\w-]+)::\s*(.*)$")
GRID_BORDER = re.compile(r"^\s*\+[-=+]+\+\s*$")
BULLET = re.compile(r"^(?:[-*•]\s|\(?[ivxlc]+\)\s|\(?\d+[.)]\s|\(?[a-z][.)]\s)")


def clean_inline(s):
    """Remove inline RST markup from one line of text."""
    s = re.sub(r":math:`\{?(.*?)\}?`", r"\1", s)            # :math:`{A^2_P}` -> A^2_P
    s = re.sub(r":\w+:`([^`<]*?)\s*(?:<[^>]*>)?`", r"\1", s)  # :ref:`text <x>` -> text
    s = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", s)         # `text <url>`_ -> text
    s = re.sub(r"``(.+?)``", r"\1", s)                       # ``code`` -> code
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)                   # **bold**
    s = re.sub(r"(?<![\w*])\*(\S[^*]*?)\*(?![\w*])", r"\1", s)  # *italic*
    s = re.sub(r"\\(.)", r"\1", s)                           # RST escapes: \* -> *, \\ -> \
    return re.sub(r"[ \t]+", " ", s).strip()


def grid_table_to_text(lines):
    """Flatten an RST grid table into one 'cell | cell' line per row."""
    border = lines[0].strip()
    cols = [m.start() for m in re.finditer(r"\+", border)]  # column edges
    rows, current = [], None
    for line in lines:
        line = line.strip()
        if GRID_BORDER.match(line):  # row separator: close the current row
            if current:
                rows.append(current)
            current = [""] * (len(cols) - 1)
            continue
        for c in range(len(cols) - 1):
            current[c] += " " + line[cols[c] + 1:cols[c + 1]].strip(" |")
    return [" | ".join(clean_inline(c) for c in r) for r in rows if any(x.strip() for x in r)]


def parse_rst(path):
    """Return (title, paragraphs, tables) for one .rst page.

    paragraphs: list of (is_heading, text)
    tables:     list of (caption, csv_filename) in page order
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    out, tables, title = [], [], None   # out: cleaned lines, "" = paragraph break
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]

        # --- heading: a text line followed by an underline of = - ~ ^ ...
        if (line.strip() and i + 1 < n and HEADING_UNDERLINE.match(lines[i + 1])
                and not HEADING_UNDERLINE.match(line)):
            text = clean_inline(line)
            title = title or text
            out += ["", "#H# " + text, ""]  # marker so the chunker can see headings
            i += 2
            continue

        # --- directive: ".. name:: argument" plus an indented body
        m = DIRECTIVE.match(line)
        if m:
            indent, name, arg = len(m[1]), m[2], m[3]
            j, body = i + 1, []
            while j < n and (not lines[j].strip()
                             or len(lines[j]) - len(lines[j].lstrip()) > indent):
                body.append(lines[j])
                j += 1
            options = {}
            content = []
            for b in body:
                om = re.match(r"^\s*:([\w-]+):\s*(.*)$", b)
                if om and not content:
                    options[om[1]] = om[2]
                elif b.strip() or content:
                    content.append(b.strip())
            if name == "csv-table":
                if "file" in options:
                    tables.append((clean_inline(arg), Path(options["file"]).name))
            elif name in ("note", "admonition", "centered", "math"):
                label = {"note": "Note:", "admonition": clean_inline(arg),
                         "centered": clean_inline(arg)}.get(name, "")
                out += ["", label] if label else [""]
                out += [clean_inline(c) for c in content] + [""]
            # image, figure, toctree and anything else: dropped (no text value)
            i = j
            continue

        # --- RST comment / link target (".. _label:"): drop
        if re.match(r"^\s*\.\.(\s|$)", line):
            i += 1
            continue

        # --- grid table
        if GRID_BORDER.match(line):
            j = i
            while j < n and lines[j].strip()[:1] in ("+", "|"):
                j += 1
            out += [""] + grid_table_to_text(lines[i:j]) + [""]
            i = j
            continue

        out.append(clean_inline(line))
        i += 1

    # Join wrapped lines into paragraphs; keep list items on their own lines.
    paragraphs, buf = [], []
    for line in out + [""]:
        if not line:
            if buf:
                paragraphs.append(buf)
                buf = []
        elif line.startswith("#H# "):
            paragraphs.append([line])
        elif BULLET.match(line) and buf:
            buf.append("\n" + line)
        else:
            buf.append(line)
    result = []
    for p in paragraphs:
        if p[0].startswith("#H# "):
            result.append((True, p[0][4:]))
        else:
            result.append((False, " ".join(p).replace(" \n", "\n").strip()))
    return title or path.stem, result, tables


def layer_from_title(title):
    """'7.2 Dnwell' -> 'Dnwell'."""
    return re.sub(r"^[\d.]+\s*", "", title).strip()


# =============================================================================
# 3. Chunk builders
# =============================================================================
def prose_chunks(stem, source, title, paragraphs):
    """Pack a page's paragraphs into chunks of <= prose_max_chars."""
    body = [t for is_h, t in paragraphs if not is_h]
    if sum(len(t) for t in body) < CFG["prose_min_chars"]:
        return []
    header = f"Section {title}"
    pieces, cur = [], []
    for is_h, text in paragraphs:
        if is_h and text == title:
            continue  # already in the header
        size = sum(len(t) + 2 for t in cur)
        # Start a new chunk if this paragraph would overflow, or at a
        # sub-heading once the current chunk has some substance.
        if cur and (size + len(text) > CFG["prose_max_chars"]
                    or (is_h and size > CFG["prose_max_chars"] // 3)):
            pieces.append(cur)
            cur = []
        cur.append(text)
    if cur:
        pieces.append(cur)
    return [{"id": f"{stem}:text:{k}", "layer": layer_from_title(title),
             "source": source, "text": header + "\n\n" + "\n\n".join(p)}
            for k, p in enumerate(pieces)
            if sum(len(t) for t in p) >= CFG["prose_min_chars"] // 2]


def clean_cell(s):
    s = re.sub(r"\\(.)", r"\1", s)  # RST escapes, as in clean_inline()
    return re.sub(r"\s+", " ", s).strip()


def read_csv(path):
    """Read a CSV into a list of cleaned rows, dropping empty rows/columns."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [[clean_cell(c) for c in r] for r in csv.reader(f)]
    rows = [r for r in rows if any(r)]
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [c for c in range(width) if any(r[c] for r in rows)]
    return [[r[c] for c in keep] for r in rows]


def rule_id(cell):
    """'* DN.Note1' -> 'DN.Note1', 'LVESD.3 (a)' -> 'LVESD.3(a)'; None if not a rule."""
    rid = re.sub(r"[*\s]", "", cell)
    return rid if RULE_ID.match(rid) else None


def join_desc(desc, values):
    """'Min width.' + 'LAYOUT: 1.7' -> 'Min width. LAYOUT: 1.7' (no '..')."""
    desc = desc.rstrip()
    if not values:
        return desc
    return f"{desc.rstrip('.')}. {values}" if desc else values


def table_chunks(stem, rst_name, title, caption, csv_path):
    rows = read_csv(csv_path)
    if len(rows) < 2:
        return []
    header = rows[0]
    for c in range(1, len(header)):     # merged header cells -> inherit left
        if not header[c]:
            header[c] = header[c - 1]
    data = rows[1:]
    tag = csv_path.stem
    source = f"{rst_name}:{csv_path.name}"
    context = f'Section {title} -- table "{caption}"'
    layer = layer_from_title(title)

    firsts = [r[0] for r in data if r[0] and r[0].lower() != "layer"]
    is_rule_table = bool(firsts) and (
        sum(rule_id(x) is not None for x in firsts) / len(firsts)
        >= CFG["rule_table_min_share"])

    if not is_rule_table:
        # Title rows: a "header" whose cells are all one merged value (e.g.
        # "Table 14.3 Maximum Line Current Density ...") is a caption, not
        # column names. Move such rows into the context line.
        while len(data) > 1 and len({h for h in header if h}) == 1:
            context += f" -- {next(h for h in header if h)}"
            header, data = data[0], data[1:]
            for c in range(1, len(header)):
                if not header[c]:
                    header[c] = header[c - 1]
        # Generic table: "Header: value; Header: value" per row, packed.
        # A row with only its first cell filled is a group label
        # ("MetalTop (6kÅ thick)") and prefixes the rows below it.
        labels = [h or f"col{c + 1}" for c, h in enumerate(header)]
        lines, group = [], None
        for r in data:
            if r[0] and not any(r[1:]) and len(r) > 2:
                group = r[0]
                continue
            cells = [(labels[c], v) for c, v in enumerate(r) if v]
            if group and r[0]:
                cells[0] = (cells[0][0], f"{group} / {cells[0][1]}")
            lines.append("; ".join(f"{k}: {v}" for k, v in cells))
        out, cur = [], []
        for line in lines:
            if cur and sum(len(x) + 1 for x in cur) + len(line) > CFG["table_group_chars"]:
                out.append(cur)
                cur = []
            cur.append(line)
        if cur:
            out.append(cur)
        return [{"id": f"{stem}:{tag}:rows{k}", "layer": layer, "source": source,
                 "text": f"{context}\nColumns: {' | '.join(labels)}\n" + "\n".join(g)}
                for k, g in enumerate(out)]

    # Rule table. A "Layer" row names the layer and, in tables with one value
    # column per voltage, carries the sub-headers (3.3V, 5V/6V).
    labels = list(header)
    layer_line, groups, current = None, {}, None
    for r in data:
        if r[0].lower() == "layer":
            layer_line = f"Layer: {r[1]}" if len(r) > 1 else None
            for c in range(2, len(r)):
                if r[c] and r[c] not in ("-", "NA"):
                    labels[c] = f"{header[c]} ({r[c]})"
            continue
        rid = rule_id(r[0]) if r[0] else None
        values = "; ".join(f"{labels[c]}: {r[c]}" for c in range(2, len(r)) if r[c])
        desc = r[1] if len(r) > 1 else ""
        if rid:
            m = RULE_BASE.match(rid)
            current = m[1] if m else rid
            # Show the rule number as printed (keeps markers like "**"), group
            # by the normalised base rule.
            line = f"Rule {r[0]}: {join_desc(desc, values)}"
        else:
            # Continuation row (empty or non-rule first cell). Before the first
            # rule it is a table-level note.
            current = current or "notes"
            first = f"{r[0]}: " if r[0] else ""
            line = f"  {first}{join_desc(desc, values)}"
        groups.setdefault(current, []).append(line)

    head = [context] + ([layer_line] if layer_line else []) + [CFG["unit_note"]]
    return [{"id": f"{stem}:{tag}:{base}", "layer": layer, "source": source,
             "text": "\n".join(head + lines)}
            for base, lines in groups.items()]


# =============================================================================
# 4. Main
# =============================================================================
def main():
    sparse_clone()
    manual = ROOT / PATHS["design_manual_dir"]
    table_dir = manual / "tables_clear"
    chunks = []
    for path in sorted(manual.glob("*.rst")):
        if path.name in CFG["skip_files"]:
            continue
        title, paragraphs, tables = parse_rst(path)
        chunks += prose_chunks(path.stem, path.name, title, paragraphs)
        for caption, fname in tables:
            if any(fname.startswith(p) for p in CFG["skip_tables"]):
                continue
            csv_path = table_dir / fname
            if not csv_path.exists():
                print(f"  WARNING: {path.name} references missing {fname}")
                continue
            chunks += table_chunks(path.stem, path.name, title, caption, csv_path)

    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"

    out = ROOT / PATHS["chunks"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    kinds = {"rule": 0, "table rows": 0, "prose": 0}
    for c in chunks:
        kinds["prose" if ":text:" in c["id"] else
              "table rows" if ":rows" in c["id"] else "rule"] += 1
    lengths = sorted(len(c["text"]) for c in chunks)
    print(f"\nwrote {len(chunks)} chunks to {out.relative_to(ROOT)}  {kinds}")
    print(f"chars per chunk: min {lengths[0]}, median {lengths[len(lengths) // 2]}, "
          f"max {lengths[-1]}")
    # Examples: one of each kind where possible.
    shown = []
    for kind in ("rule", "prose", "rows"):
        for c in chunks:
            if (kind == "rule" and ":text:" not in c["id"] and ":rows" not in c["id"]) \
                    or (kind == "prose" and ":text:" in c["id"]) \
                    or (kind == "rows" and ":rows" in c["id"]):
                if c not in shown and len(c["text"]) > 150:
                    shown.append(c)
                    break
    for c in shown[:CFG["n_examples"]]:
        print("\n" + "-" * 78)
        print(f"id={c['id']}  layer={c['layer']}  source={c['source']}")
        print(c["text"][:700])


if __name__ == "__main__":
    main()
