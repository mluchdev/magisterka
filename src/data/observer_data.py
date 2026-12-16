from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from common import DATA

OBS_DIR = DATA / "model_classification"  # observer.py output: <class>.npy, <class>_index.csv per class
MT_BENCH_CLASSES = ["DeepSeek", "Sol", "Opus"]  # classes with <class>_mt_bench files, used in train only
MIX = "_mix"  # every class has <class>_mix files (mix database): val and test only


def read_index(classes, text=False):
    """Observer index of the classes together, + `group` = the class name, `file` = the name of the .npy holding its rows."""
    columns = ["text_id", "url", "model", "label", "row_start", "row_end"] + ["text"] * text
    return pd.concat([pd.read_csv(OBS_DIR / f"{name}_index.csv", usecols=columns).assign(group=name, file=name) for name in classes],
                     ignore_index=True)


def read_arrays(classes):
    """{class: memory-mapped (n_tokens, 21) observer array}; a text's rows are arrays[group][row_start:row_end]."""
    return {name: np.load(OBS_DIR / f"{name}.npy", mmap_mode="r") for name in classes}


def read_variant(classes, suffix, text=False):
    """Index of the <class><suffix> files (suffix "_mt_bench" or MIX), group = the class."""
    index = read_index([f"{name}{suffix}" for name in classes], text)
    index["group"] = index.group.str.removesuffix(suffix)
    return index


def mix_part(urls):
    """"val" / "test" per url (50/50 by url hash): a mix text and every text written from its summary stay together."""
    return np.where(pd.util.hash_array(urls.to_numpy().astype(str)) % 2 == 0, "val", "test")


def select_texts(index, part=None, balanced=False):
    """part None: `index` unchanged. "train": every text of `index` (news), balanced = every class cut to the smallest one
    (seed 0), then the MT-Bench answers of its MT_BENCH_CLASSES. "val" / "test": the mix texts of the same classes."""
    if part is None:
        return index
    if part in ("val", "test"):
        mix = read_variant(sorted(set(index.group)), MIX, "text" in index)
        return mix[mix_part(mix.url) == part].reset_index(drop=True)
    if balanced:
        index = index.groupby("group").sample(n=index.group.value_counts().min(), random_state=0)
    classes = [name for name in MT_BENCH_CLASSES if name in set(index.group)]
    return pd.concat([index, read_variant(classes, "_mt_bench", "text" in index)], ignore_index=True)


def data_names(texts):
    """Per text from its url: "papers" / "topics" / "fullpaper" (mix database), "mt_bench" or "otb" (news)."""
    urls = texts.url.str
    return np.select([urls.startswith("mix/papers/"), urls.startswith("mix/topics/"), urls.startswith("mix/fullpaper/"),
                      urls.startswith("mt_bench/")], ["papers", "topics", "fullpaper", "mt_bench"], "otb")


def eval_masks(data, groups):
    """{set name: bool mask} over texts with data names `data` and classes `groups` (arrays). Opus = full-paper chunks:
    "papers" = ML-paper texts, "rest" = the other topics (no Opus), "mix" = both; "mix_sections" = "mix" with the Opus
    paper sections instead of the chunks."""
    papers = ((data == "papers") & (groups != "Opus")) | (data == "fullpaper")
    rest = data == "topics"
    return {"papers": papers, "rest": rest, "mix": papers | rest, "mix_sections": data != "fullpaper"}


def eval_sets(texts):
    """eval_masks applied to a DataFrame with `data` and `group`."""
    return {name: texts[mask] for name, mask in eval_masks(texts.data.to_numpy(), texts.group.to_numpy()).items()}


def collate(batch):
    """Packed, no padding: x (N,21) all tokens back to back, cu (B+1,) int32 offsets (text i = x[cu[i]:cu[i+1]]), g class ids."""
    xs, gs = zip(*batch)
    cu = torch.tensor([0, *np.cumsum([len(x) for x in xs])], dtype=torch.int32)
    return torch.cat(xs), cu, torch.tensor(gs)


@dataclass
class TokenDataset(Dataset):
    """Item = (tokens (n,21) float32, class id = index into sorted groups).
    part = "train" (news + MT-Bench) / "val" / "test" (mix database halves): see select_texts; None = all news texts."""
    classes: list
    part: str | None = None
    max_len: int | None = None
    balanced: bool = False

    def __post_init__(self):
        idx = read_index(self.classes)
        self.groups = sorted(set(idx.group))
        idx = select_texts(idx, self.part, self.balanced)
        self.arrays = read_arrays(set(idx.file))
        self.data = data_names(idx)
        self.file, self.start, self.g = idx.file.values, idx.row_start.values, idx.group.map(self.groups.index).values
        self.end = np.minimum(idx.row_end.values, self.start + self.max_len) if self.max_len else idx.row_end.values

    def __len__(self):
        return len(self.g)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.arrays[self.file[i]][self.start[i]:self.end[i]])), int(self.g[i])

    def loader(self, batch_size=32):
        return DataLoader(self, batch_size, shuffle=self.part == "train", collate_fn=collate)
