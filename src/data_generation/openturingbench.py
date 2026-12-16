import html
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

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
    no leading/trailing spaces, empty lines dropped, paragraphs joined by exactly one blank line."""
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


# quotes, dashes, primes, bullets -> ASCII, invisible characters dropped: the classes differ in them
# (Sol curly quotes, DeepSeek em dashes, Opus ASCII, HuffPost horizontal bars)
PLAIN_TYPOGRAPHY = str.maketrans({"’": "'", "‘": "'", "′": "'", "“": '"', "”": '"', "″": '"', "—": "-", "–": "-", "―": "-",
                                  "−": "-", "•": "-", "…": "...", "\xad": None, "\ufeff": None, "\u200b": None, "\u200d": None})


def clean_text(text: str) -> str:
    return strip_footers(normalize_ws(strip_labels(text))).translate(PLAIN_TYPOGRAPHY)


def load_otb(split="test"):
    """OpenTuringBench in_domain: news, 7 open LLMs (HF repo) vs human (scraped by fetch_otb_human.py). List of
    (url, text, label, model): label 0 = human (model "human"), 1 = machine; cleaned by clean_text (both classes,
    plain typography), deduplicated by text. `url` is shared by a human text and its 7 machine versions."""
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


def plain_text(text: str) -> str:
    """Markdown marks removed (their text kept), then clean_text."""
    for pattern, replacement in MARKDOWN:
        text = pattern.sub(replacement, text)
    return clean_text(text)


def load_mt_bench(name):
    """data/openrouter/<name>_mt_bench (openrouter_texts.py) in the format of load_otb, markdown marks removed, in prompt_id order."""
    shards = sorted((DATA / "openrouter" / f"{name}_mt_bench").glob("shard_*.parquet"))
    texts = pd.read_parquet(shards, columns=["prompt_id", "url", "model", "text"]).sort_values("prompt_id")
    return [(row.url, plain_text(row.text), 1, row.model) for row in texts.itertuples()]


MIX_ID = "woog/open-text-detector-mix-a"
MIX_OPUS = "anthropic/claude-opus-5-5"
N_MIX = 400  # Opus paper sections, and human texts of the other topics
PER_TOPIC = 13  # human texts drawn per topic (32 topics, 416 texts) before the N_MIX of them
CHUNK_TOKENIZER = "Qwen/Qwen3.5-0.8B-Base"  # Kev's; most tokens per character of the detectors' tokenizers
MIN_CHUNK_TOKENS, MAX_CHUNK_TOKENS = 450, 500  # length of the human paper sections (5-95%: 456-499 tokens)
PER_PAPER = 6  # Opus full-paper chunks drawn per paper (74 papers) before the N_MIX of them
SENTENCE_START = re.compile(r"[A-Z0-9\"(\[]")
REFERENCES_HEADING = re.compile(r"^#+\s*(references|bibliography)\s*$", re.I)
SENTENCE_BREAK = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))(\s+)(?=[A-Z0-9\"(\[])")
TABLE_LINE = re.compile(r"^[^\n]*\|[^\n]*\|[^\n]*\n?|^[ \t]*```.*\n?", re.M)  # markdown table rows, code fences
MATH_DELIMITER = re.compile(r"\\[()\[\]]|\$")
LATEX_ARGUMENT = re.compile(r"\\[a-zA-Z]+\{([^{}]*)\}")  # \mathbf{x} -> x
LATEX_COMMAND = re.compile(r"\\([a-zA-Z]+)")
LATEX_SYMBOL = re.compile(r"\\[^a-zA-Z]")  # \; \, \{ \# ...
LATEX_SYMBOLS = {"quad": " ", "qquad": " ", "geq": "≥", "ge": "≥", "leq": "≤", "le": "≤", "neq": "≠", "in": "∈", "times": "×",
                 "cdot": "·", "infty": "∞", "approx": "≈", "sim": "∼", "to": "→", "rightarrow": "→", "mid": "|", "ldots": "...",
                 "cdots": "...", "sum": "∑", "prod": "∏", "partial": "∂", "nabla": "∇", "sqrt": "√", "forall": "∀", "propto": "∝", "pm": "±", "left": "", "right": "",
                 "dots": "...", "top": "T", "star": "*", "ast": "*", "ell": "ℓ", "varepsilon": "ε", "varphi": "φ", "lVert": "‖",
                 "rVert": "‖", "Vert": "‖", "lvert": "|", "rvert": "|", "vert": "|", "langle": "⟨", "rangle": "⟩", "circ": "∘",
                 "dagger": "†", "otimes": "⊗", "oplus": "⊕", "odot": "⊙", "square": "□", "leftarrow": "←", "uparrow": "↑",
                 "downarrow": "↓", "mapsto": "↦", "Rightarrow": "⇒", "subseteq": "⊆", "subset": "⊂", "cup": "∪", "cap": "∩",
                 "wedge": "∧", "vee": "∨", "lceil": "⌈", "rceil": "⌉", "lfloor": "⌊", "rfloor": "⌋", "perp": "⊥", "int": "∫",
                 "setminus": "∖", "emptyset": "∅", "neg": "¬", "equiv": "≡", "gg": "≫", "ll": "≪",
                 **dict.fromkeys(["big", "Big", "bigl", "bigr", "Bigl", "Bigr", "hat", "widehat", "tilde", "widetilde", "bar",
                                  "overline", "check", "boldsymbol", "operatorname", "mathsf", "mathfrak", "mathcal", "mathbb",
                                  "mathbf", "mathrm", "text", "displaystyle", "limits", "begin", "end", "underbrace"], "")}
NUMBERED_HEADING = re.compile(r"^(#+[ \t]*)?(Appendix [A-Z]\.?|([A-Z]\.)?\d+(\.\d+)*\.?)[ \t]+[^!?\n]{1,80}$\n?", re.M)  # "## 4. Method", "A.2 Proof", "Appendix A. Tasks"
CHAT_SOURCES = {"ubuntu_irc"}  # one message per line, no sentence punctuation: left as they are
WRAP_LINE_CHARS, WRAP_SHARE, WRAP_MIN_LINES = 100, 0.9, 5  # hard-wrapped = at least 90% of >= 5 lines are <= 100 characters
# a window starting with a lowercase letter, punctuation, a backslash (LaTeX) or "(lowercase": dropped up to the first
# sentence end not followed by a lowercase letter ("U.S. continues"), or the first paragraph break
CUT_START = re.compile(r"^(?:[a-z,.;:)\]?!\\]|\([a-z]).*?(?:[.!?][\"')\]]*\s+(?=[^a-z])|\n\n)", re.S)
CUT_END = re.compile(r"^(.*[.!?][\"')\]]*)[^.!?]*$", re.S)  # everything after the last sentence end dropped
LIST_ITEM = r"(?:[*\-#>]|\d+[.)])\s"


def detokenize_writingprompts(text: str) -> str:
    """WritingPrompts is stored tokenized: "<newline>", "wasn ' t", "word ,", "`` quote ''"."""
    text = text.replace("<newline>", "\n")
    text = re.sub(r"`` ?", '"', text)
    text = re.sub(r" ?''", '"', text)
    text = re.sub(r"(\w) ?['’] ?(t|s|d|ll|re|ve|m)\b", r"\1'\2", text)
    text = re.sub(r"(\w) (n't)\b", r"\1\2", text)
    text = re.sub(r"\( ", "(", text)
    return re.sub(r" ([.,!?;:%)\]…])", r"\1", text)


def unwrap(text: str) -> str:
    """A hard-wrapped text -> one line per paragraph (words hyphenated at a line end joined); other texts unchanged."""
    text = re.sub(r"[ \t]*\r?\n[ \t]*", "\n", text)
    lines = [line for line in text.split("\n") if line]
    short = sum(len(line) <= WRAP_LINE_CHARS for line in lines)
    if len(lines) < WRAP_MIN_LINES or short < WRAP_SHARE * len(lines):
        return text
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    return re.sub(rf"(?<!\n)\n(?!\n|{LIST_ITEM})", " ", text)


def whole_sentences(text: str) -> str:
    """A window cut out of a document -> from its first sentence start to its last sentence end (unchanged where none)."""
    return CUT_END.sub(r"\1", CUT_START.sub("", text, count=1))


def mix_human_text(text: str, source: str) -> str:
    """A human topic text of the mix database without the window's surface cues (hard wraps, cut sentences, tokenization)."""
    text = html.unescape(text)
    if source in CHAT_SOURCES:
        return plain_text(text)
    if source == "writingprompts":
        text = detokenize_writingprompts(text)
    return whole_sentences(plain_text(unwrap(text)))


def latex_command(match) -> str:
    """\\alpha / \\Delta -> the Greek letter, \\geq -> its symbol (LATEX_SYMBOLS), any other command -> its name."""
    name = match[1]
    case = "CAPITAL" if name[0].isupper() else "SMALL"
    try:
        return unicodedata.lookup(f"GREEK {case} LETTER {name.upper()}")
    except KeyError:
        return LATEX_SYMBOLS.get(name, name)


def plain_math(text: str) -> str:
    """Full-paper windows only: markdown tables and numbered heading lines dropped, LaTeX math written out as plain text
    (q_{t-1} -> q t-1), like the PDF-extracted human sections."""
    text = MATH_DELIMITER.sub("", NUMBERED_HEADING.sub("", TABLE_LINE.sub("", text)))
    while LATEX_ARGUMENT.search(text):
        text = LATEX_ARGUMENT.sub(r"\1", text)
    text = LATEX_SYMBOL.sub(" ", LATEX_COMMAND.sub(latex_command, text))
    return re.sub(r"[_^{}]", " ", text)


def gap_free_runs(paper: pd.DataFrame) -> list[str]:
    """paper = one paper's windows sorted by offset; neighbours are joined where no text is missing between them, the
    reference list (from its heading to the next heading) is dropped and splits the run."""
    runs, end, in_references = [""], -1, False
    for offset, text in zip(paper.offset, paper.text):
        if offset != end:
            runs.append("")
        end = offset + len(text)
        for line in text.splitlines(keepends=True):
            if line.startswith("#"):
                if REFERENCES_HEADING.match(line) or in_references:
                    runs.append("")
                in_references = bool(REFERENCES_HEADING.match(line))
            if not in_references:
                runs[-1] += line
    return [run for run in runs if run.strip()]


def token_chunks(text: str, tokenizer) -> list[str]:
    """Whole sentences packed greedily into chunks of MIN_CHUNK_TOKENS..MAX_CHUNK_TOKENS tokens."""
    count = lambda chunk: len(tokenizer(chunk, add_special_tokens=False).input_ids)
    pieces = SENTENCE_BREAK.split(text)  # sentence, whitespace, sentence, ...
    first = next((n for n in range(0, len(pieces), 2) if SENTENCE_START.match(pieces[n])), len(pieces))
    chunks, current = [], ""
    for sentence, space in zip(pieces[first::2], pieces[first + 1::2] + [""]):
        if current and count(current + sentence) > MAX_CHUNK_TOKENS:
            chunks.append(current.strip())
            current = ""
        current += sentence + space
    chunks.append(current.strip())
    return [chunk for chunk in chunks if MIN_CHUNK_TOKENS <= count(chunk) <= MAX_CHUNK_TOKENS]


def load_fullpaper_chunks() -> pd.DataFrame:
    """Opus-written full papers: gap-free runs of windows, cleaned, cut into token_chunks; PER_PAPER per paper, then N_MIX."""
    data = pd.concat([load_dataset(MIX_ID, split=split).to_pandas() for split in ("stage1", "stage2")]).drop_duplicates("id")
    windows = data[(data.dataset == "claude_fp") & (data.generator == MIX_OPUS) & (data.label == "ai")]
    windows = windows.assign(offset=windows.id.str.extract(r"/w(\d+)")[0].astype(int)).sort_values(["group", "offset"])
    tokenizer = AutoTokenizer.from_pretrained(CHUNK_TOKENIZER)
    rows = []
    for group, paper in windows.groupby("group"):
        runs = [whole_sentences(plain_text(unwrap(plain_math(run)))) for run in gap_free_runs(paper)]
        chunks = [chunk for run in runs for chunk in token_chunks(run, tokenizer)]
        rows += [{"id": f"{group}/chunk{n}", "group": group, "source": paper.source.iloc[0], "text": chunk}
                 for n, chunk in enumerate(chunks)]
    chunks = pd.DataFrame(rows)
    return chunks.sample(frac=1, random_state=0).groupby("group").head(PER_PAPER).sample(N_MIX, random_state=0)


def load_mix():
    """Our selection of the mix database (seed 0), DataFrame id, url, kind, source, text:
    kind "opus" = N_MIX Opus ML-paper sections (one per paper), "human_section" = the human section each one stands for
    (same url "mix/papers/<group>"), both unwrap + plain_text + whole_sentences (windows end mid-sentence); "human_topic" = N_MIX human texts of the non-paper topics
    (url "mix/topics/<group>"), mix_human_text; "opus_fullpaper" = N_MIX chunks of Opus-written full papers (load_fullpaper_chunks
    per paper, url "mix/fullpaper/<group>"), plain_math, then as the sections."""
    columns = ["id", "dataset", "kind", "label", "generator", "group", "source", "text"]
    data = pd.concat([load_dataset(MIX_ID, split=split).select_columns(columns).to_pandas() for split in ("stage1", "stage2")])
    data = data.sort_values("id").drop_duplicates("id").rename(columns={"kind": "mix_kind"})

    opus = data[(data.dataset == "sections_ai") & (data.generator == MIX_OPUS) & (data.label == "ai")]
    opus = opus.assign(human_id=opus.id.str.replace(r"/(rewrite|draft)@", "/human@", regex=True))  # "<paper>/draft@<offset>"
    opus = opus[opus.human_id.isin(data.id)].drop_duplicates("group").sample(N_MIX, random_state=0)
    human_section = data.set_index("id").loc[opus.human_id].reset_index()

    topics = data[data.dataset == "human"].drop_duplicates("group")
    topics = topics.groupby("source").sample(PER_TOPIC, random_state=0).sample(N_MIX, random_state=0)

    fullpaper = load_fullpaper_chunks()

    parts = [opus.assign(kind="opus", url="mix/papers/" + opus.group),
             human_section.assign(kind="human_section", url="mix/papers/" + human_section.group),
             topics.assign(kind="human_topic", url="mix/topics/" + topics.group),
             fullpaper.assign(kind="opus_fullpaper", url="mix/fullpaper/" + fullpaper.group)]
    mix = pd.concat(parts, ignore_index=True)[["id", "url", "kind", "source", "text"]]
    texts = [mix_human_text(text, source) if kind == "human_topic"
             else text if kind == "opus_fullpaper" else whole_sentences(plain_text(unwrap(text)))
             for text, source, kind in zip(mix.text, mix.source, mix.kind)]
    return mix.assign(text=texts)


def load_mix_generated(name):
    """data/openrouter/<name>_mix (openrouter_texts.py) in the format of load_otb, plain_text, in id order."""
    shards = sorted((DATA / "openrouter" / f"{name}_mix").glob("shard_*.parquet"))
    texts = pd.read_parquet(shards, columns=["id", "url", "model", "text"]).sort_values("id")
    return [(row.url, plain_text(row.text), 1, row.model) for row in texts.itertuples()]
