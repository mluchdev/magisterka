import json
import re
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import DATA

DATASET_ID = "MLNTeam-Unical/OpenTuringBench"
HUMAN_DIR = DATA / "openturingbench"
HEADER_LINES = 8
# header lines like "Date: June 3, 2015" / "Category: LATINO VOICES": ~45% of machine texts, ~0% of human ones
LABEL = re.compile(r"^\s*(date|category|news category|subtitle|subheadline|headline|published|published on|publication|publication date)\s*:", re.I)


def strip_labels(text: str) -> str:
    """Drop machine-only "Label: value" lines from the first HEADER_LINES lines (and the blank lines they leave behind)."""
    lines = text.split("\n")
    out = []
    for line in [l for l in lines[:HEADER_LINES] if not LABEL.match(l)]:
        if not (out and not out[-1].strip() and not line.strip()):  # no double blank lines
            out.append(line)
    return "\n".join(out + lines[HEADER_LINES:])


# trailing boilerplate paragraphs (matched at paragraph start, case-insensitive): human = HuffPost promos/credits/
# corrections, machine = notes/disclaimers/placeholders/end markers.
FOOTER = re.compile(r"^[(\[]?\s*(note\b|editor[’']?s note|disclaimer|correction|update\b|end of (the )?article|your name|"
                    r"keep in touch|earlier on huff|want more\?|want to read|check (it )?out|like us on|related on huffpost|"
                    r"also on huffpost|do you have|have something to|for a constant|this (post|story|article) (was|has|originally)|"
                    r"(additional )?reporting by|writing by|editing by|follow .{0,60} on (twitter|facebook|instagram)|"
                    r"watch the (video|full)|click (here|through)|sign up for|to read more|you can read|a version of|for more on\b|about the author|need help\?|head over to|"
                    r"[-*#_=~ ]+$)", re.I)
CREDIT = re.compile(r"\s*\((additional )?(reporting|writing|editing)\b[^()]*\)\s*$", re.I)  # "... (Reporting by X; Editing by Y)"
MAX_FOOTER = 4


def normalize_ws(text: str) -> str:
    """Same whitespace as the human scraper (fetch_otb_human.clean_text): runs of whitespace inside a line -> one space,
    no leading/trailing spaces, empty lines dropped, paragraphs joined by exactly one blank line. Typography is untouched."""
    lines = (re.sub(r"\s+", " ", l).strip() for l in text.split("\n"))
    return "\n\n".join(l for l in lines if l)


def strip_footers(text: str) -> str:
    """Drop up to MAX_FOOTER trailing boilerplate paragraphs (FOOTER) and a trailing parenthesised credit (CREDIT)."""
    paras = text.split("\n\n")
    for _ in range(MAX_FOOTER):
        if len(paras) > 3 and FOOTER.match(paras[-1]):  # never eat the title/date header + first paragraph
            paras.pop()
    paras[-1] = CREDIT.sub("", paras[-1])
    return "\n\n".join(paras)


def clean_text(text: str) -> str:
    return strip_footers(normalize_ws(strip_labels(text)))


def load_otb(split="test"):
    """OpenTuringBench in_domain: news, 7 open LLMs (HF repo) vs human (scraped by fetch_otb_human.py). List of
    (url, text, label, model): label 0 = human (model "human"), 1 = machine; cleaned by clean_text (both classes,
    typography kept), deduplicated by text. `url` is shared by a human text and its 7 machine versions."""
    rows = list(load_dataset(DATASET_ID, "in_domain", split=split).select_columns(["url", "content", "model"]))
    rows += [json.loads(line) for line in (HUMAN_DIR / f"human_{split}.jsonl").read_text().splitlines() if line]
    items = {}
    for r in rows:
        text = clean_text(r["content"])
        if text.strip():
            items.setdefault(text, (r["url"], text, int(r["model"] != "human"), r["model"]))
    return list(items.values())


# a markdown header line: "# heading", "**bold line**", "*italic line*", "---" (DeepSeek's category/date/headline lines)
HEADER_LINE = re.compile(r"^\s*(#+\s.*|\*\*.*\*\*|\*[^*].*\*|[-*_]{3,})\s*$")
MARKDOWN = [(re.compile(r"\*\*(.+?)\*\*"), r"\1"),  # bold
            (re.compile(r"(?<![*\w])\*(?![\s*])(.+?)(?<![\s*])\*(?![*\w])"), r"\1"),  # italic
            (re.compile(r"^[ \t]*(#[# \t]*|[-*_]{3,}[ \t]*)$", re.M), ""),  # lines of only marks: "###", "# # #", "---"
            (re.compile(r"^#+[ \t]*", re.M), "")]  # heading marks


HEADER_WORDS = 40  # a header paragraph is shorter; stops an article written entirely in bold from being dropped


def is_header(paragraph: str, title: str, date: str, category: str) -> bool:
    """Short leading paragraph made only of markdown header / label lines, or a plain line repeating the date, category or title."""
    if len(paragraph.split()) > HEADER_WORDS:
        return False
    plain = paragraph.replace("*", "").replace("#", "").strip().lower()
    repeats = len(plain.split()) < 15 and (plain.startswith(category.lower()) or date.lower() in plain or title.lower() in plain)
    return repeats or all(HEADER_LINE.match(line) or LABEL.match(line) or not line.strip() for line in paragraph.split("\n"))


def strip_markdown(text: str, title: str, date: str, category: str) -> str:
    """OpenRouter models (DeepSeek) start with a markdown header (category, date, headline, subtitle) and use markdown in
    the body; OTB and human texts use neither. The header (leading is_header paragraphs) is replaced by the human texts'
    header "title\n\nMonth D, YYYY\n\n", markdown marks in the body are removed (their text is kept)."""
    paragraphs = text.strip().split("\n\n")
    while paragraphs and is_header(paragraphs[0], title, date, category):
        paragraphs.pop(0)
    body = "\n\n".join(paragraphs)
    for pattern, replacement in MARKDOWN:
        body = pattern.sub(replacement, body)
    return f"{title}\n\n{date}\n\n{body}"


def load_openrouter(name):
    """Every text of data/openrouter/<name> (openrouter_texts.py; urls of all OTB splits) in the format of load_otb:
    (url, text, 1, model), markdown stripped (strip_markdown) and cleaned by clean_text, in prompt_id order."""
    shards = sorted((DATA / "openrouter" / name).glob("shard_*.parquet"))
    texts = pd.read_parquet(shards, columns=["prompt_id", "url", "model", "title", "date", "category", "text"]).sort_values("prompt_id")
    return [(row.url, clean_text(strip_markdown(row.text, row.title, row.date, row.category)), 1, row.model) for row in texts.itertuples()]
