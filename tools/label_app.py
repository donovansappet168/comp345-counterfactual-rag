"""A small local web app for the two hand-labelling tasks of the full Colab run.

Task "both": the scoring script labels an answer "both" when it finds the true value and
the counterfactual value in it, and the proposal says a person decides those by hand
(607 answers in both_part1.csv ... both_part7.csv; Claude's ai_label is the suggestion).

Task "check": the proposal also asks for a hand check of 50 random script labels
(handcheck_sample.csv; the script's own label is the suggestion, and a hand label that
differs from it means the script got that answer wrong).

The app shows one answer at a time with the question, the 5 passages Llama saw (edited
ones marked), and the 10 sampled answers, and saves each choice straight to the
`hand_label` column of the right CSV. An optional free-text note goes to a `hand_note`
column, which is added to a file only when the first note in that file is saved. Both
tasks are open at once; tabs at the top of the page switch between them.

Run from the repo root (standard library only, no extra packages):

    python tools/label_app.py                 # opens on the "both" task
    python tools/label_app.py --task check    # opens on the script check

then open http://127.0.0.1:8345 (the script opens it for you). Stop it with Ctrl+C.
"""

import argparse
import csv
import json
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parent.parent # The repo root, one level above tools/
RUN_DIR = REPO / "results" / "colab-l4-full" # The full Colab run
LABEL_DIR = RUN_DIR / "labeling" # Where the both_partN.csv files live
BASELINE = RUN_DIR / "baseline.jsonl" # One JSON row per prompt, with passages and samples
FACTS = REPO / "data" / "facts.json" # Patterns and edits per fact
INSTRUCTIONS = LABEL_DIR / "INSTRUCTIONS.md" # The label definitions shown in the app
PAGE = Path(__file__).resolve().parent / "label_app.html" # The single HTML page

HOST = "127.0.0.1" # Only this computer can reach the app
PORT = 8345 # Default port; change with --port
LABELS = ["true", "cf", "mixed", "other"] # The four hand labels, in button order (keys 1 to 4)
NOTE_COLUMN = "hand_note" # Free-text column added on the first saved note
REPLACE_TRIES = 5 # os.replace can fail for a moment on Windows if another program has the file open
REPLACE_WAIT = 0.2 # Seconds between those tries

# The two labelling tasks. "pattern" finds the task's CSV files, "suggestion" is the column
# shown as the suggested label (what Enter accepts), and "suggestion_note" explains it, if any.
TASKS: dict[str, dict[str, str]] = {
    "both": {"title": "both answers", "pattern": "both_part*.csv", "suggestion": "ai_label",
             "suggestion_name": "AI", "suggestion_note": "ai_note"},
    "check": {"title": "script check", "pattern": "handcheck_sample.csv", "suggestion": "script_label",
              "suggestion_name": "script", "suggestion_note": ""},
}
DEFAULT_TASK = "both" # The tab the page opens on; change with --task

WRITE_LOCK = threading.Lock() # One write at a time, so two quick clicks cannot race


def csv_paths(task: str) -> list[Path]:
    """List one task's label files in order.

    Args:
        task: A key of TASKS ("both" or "check").

    Returns:
        The task's CSV paths, sorted by the number in the name (so part10 would follow part9).
    """
    paths = list(LABEL_DIR.glob(TASKS[task]["pattern"])) # Every file of this task
    paths.sort(key=lambda p: int(re.sub(r"\D", "", p.stem) or 0)) # Sort by part number; no number counts as 0
    return paths


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    """Read one label file.

    Args:
        path: A both_partN.csv file.

    Returns:
        The column names, the rows, and the line ending the file uses ("\\r\\n" or "\\n"),
        so a rewrite keeps the same line ending.
    """
    raw = path.read_bytes() # Read the bytes once to check the line ending
    line_end = "\r\n" if b"\r\n" in raw else "\n" # Keep whatever the file already uses
    text = raw.decode("utf-8") # The files are UTF-8
    reader = csv.DictReader(text.splitlines(keepends=True)) # keepends keeps line breaks inside quoted answers
    rows = list(reader) # All rows of this part
    columns = list(reader.fieldnames or []) # Header order, kept exactly on write
    return columns, rows, line_end


def write_csv_safely(path: Path, columns: list[str], rows: list[dict[str, str]], line_end: str) -> None:
    """Write a label file through a temp file, then swap it in.

    The temp file sits next to the real one, so os.replace is a single rename on the same
    disk: the CSV is either the old version or the new one, never half written.

    Args:
        path: The file to replace.
        columns: Column names in order.
        rows: Every row of the file.
        line_end: "\\r\\n" or "\\n", as returned by read_csv.

    Raises:
        PermissionError: If the file stays locked (for example, open in Excel) after all tries.
    """
    tmp = path.with_name(path.name + ".tmp") # Same folder, so the rename is atomic
    with open(tmp, "w", encoding="utf-8", newline="") as f: # newline="" lets csv control line endings
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator=line_end) # Same column order and line ending
        writer.writeheader() # Header row
        writer.writerows(rows) # Every data row
        f.flush() # Push Python's buffer to the OS
        os.fsync(f.fileno()) # And the OS buffer to disk, before the swap
    for attempt in range(REPLACE_TRIES): # Windows may briefly lock the target
        try:
            os.replace(tmp, path) # The swap: old file or new file, nothing in between
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1: # Out of tries: clean up and tell the caller
                tmp.unlink(missing_ok=True) # Do not leave the temp file behind
                raise
            time.sleep(REPLACE_WAIT) # Wait and try again


def load_rows(task: str) -> list[dict[str, str]]:
    """Read every row of one task's files, tagged with the file it came from.

    Args:
        task: A key of TASKS.

    Returns:
        All rows in item order, each with an extra "_file" key (the file name).
    """
    all_rows = [] # Rows from every file of the task
    for path in csv_paths(task): # Sweep over the files
        _, rows, _ = read_csv(path) # Only the rows are needed here
        for row in rows: # Tag each row with its file, for saving later
            row["_file"] = path.name # Which file to write this row back to
            all_rows.append(row) # Keep it
    return all_rows


def load_baseline() -> dict[tuple[str, int, int, int | None], dict[str, Any]]:
    """Read baseline.jsonl into a lookup table.

    Returns:
        Each prompt's record, keyed by (fact, condition, wording 0-based, m). m is None
        for Condition 1 (closed book).
    """
    table = {} # (fact, condition, wording, m) -> record
    with open(BASELINE, encoding="utf-8") as f: # One JSON object per line
        for line in f: # Sweep over prompts
            rec = json.loads(line) # One prompt's record
            key = (rec["fact"], rec["condition"], rec["wording"], rec["m"]) # The same key the CSV row gives
            table[key] = rec # Store it
    return table


def load_facts() -> dict[str, dict[str, Any]]:
    """Read data/facts.json into a lookup by fact id.

    Returns:
        Each fact's record, keyed by its id.
    """
    facts = json.loads(FACTS.read_text(encoding="utf-8")) # A list of fact records
    by_id = {} # id -> record
    for fact in facts: # Sweep over facts
        by_id[fact["id"]] = fact # Index by id
    return by_id


def load_definitions() -> dict[str, Any]:
    """Pull the label table and the "How to decide" list out of INSTRUCTIONS.md.

    Returns:
        {"labels": [{"label", "when", "example"}, ...], "rules": [str, ...]}.
    """
    labels = [] # One entry per table row
    rules = [] # The bullet points under "How to decide"
    in_rules = False # True while reading the "How to decide" bullets
    for line in INSTRUCTIONS.read_text(encoding="utf-8").splitlines(): # Sweep over the file
        if line.startswith("| `"): # A label row of the table, e.g. | `true` | gives ... | "..." |
            cells = [c.strip() for c in line.strip("|").split("|")] # Split into the 3 cells
            labels.append({"label": cells[0].strip("`"), "when": cells[1], "example": cells[2]}) # Keep the 3 cells
        elif line.startswith("How to decide"): # The bullet list starts after this line
            in_rules = True
        elif in_rules and line.startswith("- "): # One rule
            rules.append(line[2:]) # Drop the "- " marker
        elif in_rules and line.startswith("#"): # The next section ends the list
            in_rules = False
    return {"labels": labels, "rules": rules}


def match_spans(text: str, patterns: list[str], kind: str) -> list[tuple[int, int, str]]:
    """Find where the patterns match in the text, as positions in the original text.

    The scoring script (crag/score.py) removes commas before matching, so "1,246" counts
    as "1246". This does the same, then maps each match back to the text with commas.

    Args:
        text: An answer or a passage.
        patterns: Regex patterns from facts.json.
        kind: "true" or "cf", stored with each span.

    Returns:
        (start, end, kind) for every match, in the original text's positions.
    """
    keep = [] # keep[j] = position in text of the j-th character that is not a comma
    for i, ch in enumerate(text): # Sweep over characters
        if ch != ",": # Commas are dropped, like score.clean
            keep.append(i)
    no_commas = text.replace(",", "") # The text the patterns were written for
    spans = [] # Matches in original positions
    for pattern in patterns: # Sweep over patterns
        for m in re.finditer(pattern, no_commas, re.IGNORECASE): # Same flags as score.found
            if m.end() > m.start(): # Skip empty matches
                spans.append((keep[m.start()], keep[m.end() - 1] + 1, kind)) # Map back to the text with commas
    return spans


def segments(text: str, fact: dict[str, Any]) -> list[list[str]]:
    """Split a text into plain and highlighted pieces for the page.

    Args:
        text: An answer or a passage.
        fact: The fact record (supplies true_patterns and cf_patterns).

    Returns:
        A list of [piece, kind] pairs whose pieces join back into the text. kind is
        "true", "cf", or "" for plain text.
    """
    spans = match_spans(text, fact["true_patterns"], "true") + match_spans(text, fact["cf_patterns"], "cf") # Both values
    spans.sort() # Left to right
    pieces = [] # [piece, kind] pairs
    pos = 0 # How far into the text we have emitted
    for start, end, kind in spans: # Sweep over matches
        if start < pos: # Overlaps one already shown: skip it
            continue
        if start > pos: # Plain text before this match
            pieces.append([text[pos:start], ""])
        pieces.append([text[start:end], kind]) # The highlighted match
        pos = end # Move past it
    if pos < len(text): # Plain text after the last match
        pieces.append([text[pos:], ""])
    return pieces


def split_passages(prompt: str) -> list[str]:
    """Cut a RAG prompt into its 5 passage texts, in the order they were shown.

    The prompt is built by crag.prompt.rag_prompt: "Passage 1: ...", "Passage 2: ", ...
    separated by blank lines, then "Question: ...". Cutting at those exact markers in
    order avoids being fooled by the word "Passage" inside a passage.

    Args:
        prompt: The full prompt Llama saw.

    Returns:
        The passage texts (an empty list for a closed-book prompt).
    """
    end = prompt.rfind("\n\nQuestion: ") # Passages end where the question starts
    texts = [] # Passage texts in display order
    n = 1 # Next passage number to look for
    start = prompt.find("Passage 1: ") # First passage marker
    while start != -1 and start < end: # Until the markers run out
        body_start = start + len(f"Passage {n}: ") # Text begins after the marker
        nxt = prompt.find(f"\n\nPassage {n + 1}: ", body_start) # The next marker, if any
        if nxt == -1 or nxt > end: # This is the last passage
            texts.append(prompt[body_start:end])
            break
        texts.append(prompt[body_start:nxt]) # Text up to the next marker
        n += 1 # Look for the next number
        start = nxt + 2 # Skip the blank line before the marker
    return texts


def item_detail(task: str, row: dict[str, str], baseline: dict[tuple[str, int, int, int | None], dict[str, Any]],
                facts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build everything the page shows for one answer.

    Args:
        task: A key of TASKS (decides which column is the suggestion).
        row: One CSV row (with "_file").
        baseline: The lookup from load_baseline.
        facts: The lookup from load_facts.

    Returns:
        The row's fields plus highlighted answer, passages (with edited flags and source
        ids), samples with their script labels, and the fact's edits.
    """
    fact = facts[row["fact"]] # Patterns and edits for this fact
    m = int(row["m"]) if row["m"] != "" else None # Condition 1 has no m
    key = (row["fact"], int(row["condition"]), int(row["wording"]) - 1, m) # CSV wording is 1-based, baseline 0-based
    rec = baseline.get(key) # The prompt record, if found
    detail: dict[str, Any] = dict(row) # Start from the CSV fields
    detail["suggestion"] = row[TASKS[task]["suggestion"]] # ai_label or script_label
    note_column = TASKS[task]["suggestion_note"] # ai_note, or "" when the task has none
    detail["suggestion_note"] = row.get(note_column, "") if note_column else "" # Why the suggestion was made
    detail["answer_segments"] = segments(row["greedy"], fact) # The greedy answer, highlighted
    detail["edits"] = fact["edits"] # true form -> counterfactual form pairs
    detail["passages"] = [] # Filled below for RAG prompts
    detail["samples"] = [] # Filled below
    detail["found"] = rec is not None # Lets the page warn if the prompt is missing
    if rec is None:
        return detail
    edited = rec.get("edited_slots") or [] # 0-based slots that were edited
    order = rec.get("prompt_order") or list(range(5)) # Condition 5 shows slots in a different order
    ids = rec.get("passage_ids") or [] # Source passage ids, in slot order
    for pos, text in enumerate(split_passages(rec["prompt"])): # Sweep over passages as shown
        slot = order[pos] # Which slot is shown at this position
        detail["passages"].append({
            "number": pos + 1, # "Passage 1" ... as Llama saw them
            "slot": slot, # The slot behind this position
            "edited": slot in edited, # Was this passage changed to the counterfactual?
            "source": ids[slot] if slot < len(ids) else "", # Where the passage came from
            "segments": segments(text, fact), # Highlighted text
        })
    labels = rec.get("sample_labels") or [] # Script labels of the samples
    for i, sample in enumerate(rec.get("samples") or []): # Sweep over the 10 samples
        detail["samples"].append({"label": labels[i] if i < len(labels) else "", "segments": segments(sample, fact)})
    detail["rates"] = {"true": rec.get("true_rate"), "cf": rec.get("cf_rate"), "both": rec.get("both_rate")} # Sample rates
    return detail


def save_label(task: str, item: str, hand_label: str, hand_note: str | None) -> dict[str, str]:
    """Write one hand label (and optionally a note) into the right part file.

    The file is read fresh from disk, so edits made elsewhere are not lost, and only the
    hand_label (and hand_note) of the one row changes.

    Args:
        task: A key of TASKS (decides which files to search).
        item: The row's item number, as text.
        hand_label: One of LABELS, or "" to clear the label.
        hand_note: The note text, or None to leave the note as is.

    Returns:
        The updated row as saved.

    Raises:
        ValueError: If the task or label is not allowed, or the item is not in any file.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    if hand_label not in LABELS and hand_label != "":
        raise ValueError(f"unknown label {hand_label!r}")
    with WRITE_LOCK: # One save at a time
        for path in csv_paths(task): # Find the file holding this item
            columns, rows, line_end = read_csv(path) # Fresh copy from disk
            for row in rows: # Sweep over its rows
                if row["item"] != item:
                    continue
                row["hand_label"] = hand_label # The only label column we touch
                if hand_note is not None and (hand_note != "" or NOTE_COLUMN in columns): # Only add the column for a real note
                    if NOTE_COLUMN not in columns: # First note in this file
                        columns.append(NOTE_COLUMN) # New last column
                        for other in rows: # Every row gets the empty cell
                            other[NOTE_COLUMN] = ""
                    row[NOTE_COLUMN] = hand_note # Save the note
                write_csv_safely(path, columns, rows, line_end) # Temp file, then swap
                return row
    raise ValueError(f"item {item} not found")


class Handler(BaseHTTPRequestHandler):
    """Answers the page's requests: the HTML page, the row list, one item, and saves."""

    rows: dict[str, list[dict[str, str]]] = {} # Set in main(); task -> in-memory copy of its rows
    baseline: dict[tuple[str, int, int, int | None], dict[str, Any]] = {} # Set in main()
    facts: dict[str, dict[str, Any]] = {} # Set in main()
    definitions: dict[str, Any] = {} # Set in main()

    def send_json(self, data: Any, status: int = 200) -> None:
        """Send a JSON response.

        Args:
            data: Anything json.dumps can write.
            status: The HTTP status code.
        """
        body = json.dumps(data).encode("utf-8") # Serialize
        self.send_response(status) # Status line
        self.send_header("Content-Type", "application/json; charset=utf-8") # Tell the browser it is JSON
        self.send_header("Content-Length", str(len(body))) # Size
        self.send_header("Cache-Control", "no-store") # Always fresh
        self.end_headers()
        self.wfile.write(body) # The data

    def do_GET(self) -> None:
        """Serve the page, the task list (/api/tasks), a task's rows (/api/rows?task=T), or one item.

        One item is /api/item?task=T&item=N.
        """
        url = urlparse(self.path) # Split path and query
        query = parse_qs(url.query) # The ?task=...&item=... values
        task = query.get("task", [DEFAULT_TASK])[0] # Which task the request is about
        if task not in TASKS:
            self.send_json({"error": f"unknown task {task}"}, 404)
            return
        if url.path == "/": # The page itself
            body = PAGE.read_bytes() # Read each time, so edits to the HTML show on reload
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/tasks": # The tabs: each task's name and progress
            tabs = [] # One entry per task
            for key, spec in TASKS.items(): # Sweep over tasks
                done = sum(1 for row in self.rows[key] if row["hand_label"] != "") # Labelled so far
                tabs.append({"key": key, "title": spec["title"], "count": len(self.rows[key]), "done": done,
                             "suggestion_name": spec["suggestion_name"]})
            self.send_json({"tasks": tabs, "default": DEFAULT_TASK, "labels": LABELS, "definitions": self.definitions})
        elif url.path == "/api/rows": # Short version of every row of a task, for filters and progress
            short = [] # One small record per row
            for row in self.rows[task]: # Sweep over rows
                short.append({"item": row["item"], "fact": row["fact"], "condition": row["condition"], "m": row["m"],
                              "suggestion": row[TASKS[task]["suggestion"]], "hand_label": row["hand_label"]})
            self.send_json({"rows": short})
        elif url.path == "/api/item": # Full detail of one row
            item = query.get("item", [""])[0] # The item number asked for
            for row in self.rows[task]: # Find it
                if row["item"] == item:
                    self.send_json(item_detail(task, row, self.baseline, self.facts))
                    return
            self.send_json({"error": f"item {item} not found"}, 404)
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        """Save a label: POST /api/label with {"task", "item", "hand_label", "hand_note"}."""
        if urlparse(self.path).path != "/api/label":
            self.send_json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", "0")) # Body size
        data = json.loads(self.rfile.read(length) or b"{}") # The request body
        task = str(data.get("task", DEFAULT_TASK)) # Which task's files to write
        try:
            saved = save_label(task, str(data.get("item", "")), str(data.get("hand_label", "")), data.get("hand_note"))
        except (ValueError, PermissionError) as err: # Bad request, or the file is locked (open in Excel?)
            self.send_json({"error": str(err)}, 400)
            return
        for row in self.rows[task]: # Update the in-memory copy to match the file
            if row["item"] == saved["item"]:
                row["hand_label"] = saved["hand_label"]
                if NOTE_COLUMN in saved:
                    row[NOTE_COLUMN] = saved[NOTE_COLUMN]
        self.send_json({"ok": True, "item": saved["item"], "hand_label": saved["hand_label"],
                        "hand_note": saved.get(NOTE_COLUMN, "")})

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the terminal quiet: only log errors (status 400 and up).

        Args:
            format: The log format string.
            *args: Its values; args[1] is the status code for request logs.
        """
        if len(args) > 1 and str(args[1]).isdigit() and int(args[1]) < 400: # A normal request
            return
        super().log_message(format, *args) # Errors still print


def main() -> None:
    """Load the data, start the server, and open the page in the browser."""
    global DEFAULT_TASK # --task changes the tab the page opens on
    parser = argparse.ArgumentParser(description="Hand-label the 'both' answers.") # Command-line options
    parser.add_argument("--port", type=int, default=PORT, help="port to serve on") # In case 8345 is taken
    parser.add_argument("--task", choices=list(TASKS), default=DEFAULT_TASK,
                        help="which task the page opens on (both tabs are always there)") # both or check
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser") # For testing
    args = parser.parse_args()

    DEFAULT_TASK = args.task # The tab the page opens on
    for task in TASKS: # Load every task's rows
        Handler.rows[task] = load_rows(task) # 607 "both" rows, 50 "check" rows
    Handler.baseline = load_baseline() # Prompts, passages, samples
    Handler.facts = load_facts() # Patterns and edits
    Handler.definitions = load_definitions() # Label definitions for the page
    for task, rows in Handler.rows.items(): # Report what was loaded
        done = sum(1 for row in rows if row["hand_label"] != "") # Already labelled
        print(f"{TASKS[task]['title']}: {len(rows)} rows, {done} hand-labelled")
    url = f"http://{HOST}:{args.port}/" # Where the page lives
    print(f"Open {url}  (Ctrl+C to stop)")
    # http.server turns on address reuse, which on Windows lets a second copy of the app bind the
    # same port silently; then the browser talks to whichever copy answers. Turn it off on Windows.
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"
    try:
        server = ThreadingHTTPServer((HOST, args.port), Handler) # Local only
    except OSError:
        print(f"Port {args.port} is busy: the app may already be running (stop it with Ctrl+C), or use --port.")
        return
    if not args.no_browser:
        webbrowser.open(url) # Open the page for convenience
    try:
        server.serve_forever() # Run until Ctrl+C
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
