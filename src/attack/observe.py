import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # flat modules in src/
from common import DATA
from data_generation.observer import Observer, run

SPLIT = "test"  # every data/attacks/<SPLIT>_*.jsonl is observed


def main():
    """Nemotron observer on data/attacks/<SPLIT>_<attack>.jsonl -> data/observer/<SPLIT>_atk_<attack>.* (vLLM venv; Nano 4B summaries + Ultra API scores, $NVIDIA_API_KEY)."""
    obs = Observer()
    for path in sorted((DATA / "attacks").glob(f"{SPLIT}_*.jsonl")):
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        run(f"{SPLIT}_atk_{path.stem[len(SPLIT) + 1:]}", [(r["text_id"], r["url"], r["text"], 1, r["model"]) for r in rows], obs)


if __name__ == "__main__":
    main()
