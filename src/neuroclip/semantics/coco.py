"""Join NSD stimulus ids to COCO captions and instance labels."""

from __future__ import annotations

import csv
import json
import logging
import zipfile
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)

STIM_INFO_RELATIVE = Path("nsddata") / "experiments" / "nsd" / "nsd_stim_info_merged.csv"
ANNOTATION_NAMES = (
    "captions_train2017.json",
    "captions_val2017.json",
    "instances_train2017.json",
    "instances_val2017.json",
)


def stim_info_path(nsd_root: Path) -> Path:
    return Path(nsd_root) / STIM_INFO_RELATIVE


def annotation_dir(external_root: Path) -> Path:
    return Path(external_root) / "coco" / "annotations"


def ensure_annotations(zip_path: Path, destination: Path) -> None:
    """Extract the four COCO json files. Missing files are taken from the zip."""
    destination.mkdir(parents=True, exist_ok=True)
    missing = [name for name in ANNOTATION_NAMES if not (destination / name).is_file()]
    if not missing:
        return
    if not zip_path.is_file():
        raise FileNotFoundError(
            f"COCO annotations are incomplete under {destination} and {zip_path} is missing"
        )
    with zipfile.ZipFile(zip_path) as archive:
        for name in missing:
            member = f"annotations/{name}"
            if member not in archive.namelist():
                raise KeyError(f"{zip_path} has no {member}")
            LOGGER.info("Extracting %s", member)
            archive.extract(member, destination.parent)


def load_nsd_coco_map(path: Path) -> dict[int, tuple[int, str]]:
    """Map 0-based nsdId to ``(cocoId, cocoSplit)``."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        fields = {name.lower(): name for name in reader.fieldnames}
        for required in ("nsdid", "cocoid", "cocosplit"):
            if required not in fields:
                raise KeyError(f"{path} is missing a {required} column; columns={list(reader.fieldnames)}")
        raw = []
        for row in reader:
            nsd_id = int(float(row[fields["nsdid"]]))
            coco_id = int(float(row[fields["cocoid"]]))
            split = str(row[fields["cocosplit"]]).strip()
            raw.append((nsd_id, coco_id, split))
    if not raw:
        raise ValueError(f"{path} has no rows")
    nsd_values = [item[0] for item in raw]
    shift = 1 if min(nsd_values) >= 1 else 0
    mapping = {}
    for nsd_id, coco_id, split in raw:
        mapping[int(nsd_id) - shift] = (coco_id, split)
    return mapping


def _load_json(path: Path) -> dict:
    LOGGER.info("Loading %s", path.name)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_semantic_tables(
    nsd_ids: np.ndarray,
    stim_csv: Path,
    annotations: Path,
) -> dict:
    """Labels and caption strings for the requested 0-based NSD ids."""
    mapping = load_nsd_coco_map(stim_csv)
    instances = {}
    captions = {}
    categories = None
    for split in ("train2017", "val2017"):
        inst = _load_json(annotations / f"instances_{split}.json")
        cap = _load_json(annotations / f"captions_{split}.json")
        if categories is None:
            categories = inst["categories"]
        for item in inst["annotations"]:
            instances.setdefault(int(item["image_id"]), []).append(int(item["category_id"]))
        for item in cap["annotations"]:
            captions.setdefault(int(item["image_id"]), []).append(str(item["caption"]))

    category_rows = []
    supercategories = []
    column_of = {}
    super_of = {}
    for category in categories:
        name = str(category["name"])
        super_name = str(category["supercategory"])
        column_of[int(category["id"])] = len(category_rows)
        if super_name not in super_of:
            super_of[super_name] = len(supercategories)
            supercategories.append(super_name)
        category_rows.append(
            {
                "index": len(category_rows),
                "coco_id": int(category["id"]),
                "name": name,
                "supercategory": super_name,
            }
        )
    if len(category_rows) != 80:
        raise ValueError(f"Expected 80 COCO categories, found {len(category_rows)}")

    ids = np.asarray(nsd_ids, dtype=np.int64)
    multi_hot = np.zeros((ids.size, 80), dtype=np.uint8)
    super_hot = np.zeros((ids.size, len(supercategories)), dtype=np.uint8)
    has_coco = np.zeros(ids.size, dtype=bool)
    has_caption = np.zeros(ids.size, dtype=bool)
    has_instance = np.zeros(ids.size, dtype=bool)
    splits = []
    caption_lists: list[list[str]] = []
    missing = 0
    for row, nsd_id in enumerate(ids.tolist()):
        found = mapping.get(int(nsd_id))
        if found is None or found[0] <= 0:
            missing += 1
            splits.append("")
            caption_lists.append([])
            continue
        coco_id, split = found
        has_coco[row] = True
        splits.append(split)
        texts = captions.get(coco_id, [])
        texts = [text.strip() for text in texts if text and text.strip()]
        caption_lists.append(texts[:5])
        has_caption[row] = bool(caption_lists[-1])
        category_ids = instances.get(coco_id, [])
        has_instance[row] = coco_id in instances
        for category_id in category_ids:
            column = column_of.get(int(category_id))
            if column is None:
                continue
            multi_hot[row, column] = 1
            super_hot[row, super_of[category_rows[column]["supercategory"]]] = 1
    LOGGER.info(
        "Semantic join: %s ids, %s missing from NSD map, %s with captions, %s with instances",
        ids.size,
        missing,
        int(has_caption.sum()),
        int(has_instance.sum()),
    )
    return {
        "ids": ids,
        "multi_hot": multi_hot,
        "super_hot": super_hot,
        "has_coco": has_coco,
        "has_caption": has_caption,
        "has_instance": has_instance,
        "splits": splits,
        "captions": caption_lists,
        "categories": category_rows,
        "supercategories": supercategories,
        "missing_from_map": int(missing),
    }


def save_semantic_bundle(directory: Path, tables: dict, caption_embeddings: np.ndarray, prompt_embeddings: np.ndarray, threshold: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / "labels.npz",
        ids=tables["ids"],
        multi_hot=tables["multi_hot"],
        super_hot=tables["super_hot"],
        has_coco=tables["has_coco"],
        has_caption=tables["has_caption"],
        has_instance=tables["has_instance"],
    )
    np.savez_compressed(directory / "caption_embeddings.npz", ids=tables["ids"], embeddings=caption_embeddings)
    np.savez_compressed(
        directory / "prompt_embeddings.npz",
        names=np.asarray([row["name"] for row in tables["categories"]]),
        embeddings=prompt_embeddings,
    )
    payload = {
        "categories": tables["categories"],
        "supercategories": tables["supercategories"],
        "threshold": threshold,
        "missing_from_map": tables["missing_from_map"],
    }
    (directory / "categories.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    caption_path = directory / "captions.json"
    caption_path.write_text(
        json.dumps({str(int(nsd_id)): texts for nsd_id, texts in zip(tables["ids"].tolist(), tables["captions"])}, ensure_ascii=False),
        encoding="utf-8",
    )


def load_semantic_bundle(directory: Path) -> dict:
    labels = np.load(directory / "labels.npz")
    captions = np.load(directory / "caption_embeddings.npz")
    prompts = np.load(directory / "prompt_embeddings.npz")
    meta = json.loads((directory / "categories.json").read_text(encoding="utf-8"))
    return {
        "ids": labels["ids"].astype(np.int64, copy=False),
        "multi_hot": labels["multi_hot"].astype(bool, copy=False),
        "super_hot": labels["super_hot"].astype(bool, copy=False),
        "has_caption": labels["has_caption"].astype(bool, copy=False),
        "has_instance": labels["has_instance"].astype(bool, copy=False),
        "caption_embeddings": np.asarray(captions["embeddings"], dtype=np.float32),
        "prompt_embeddings": np.asarray(prompts["embeddings"], dtype=np.float32),
        "prompt_names": [str(name) for name in prompts["names"].tolist()],
        "categories": meta["categories"],
        "supercategories": meta["supercategories"],
        "threshold": float(meta["threshold"]["threshold"]),
        "threshold_record": meta["threshold"],
    }


def lookup_rows(stored_ids: np.ndarray, query_ids: np.ndarray) -> np.ndarray:
    index = {int(image_id): row for row, image_id in enumerate(np.asarray(stored_ids).tolist())}
    missing = [int(image_id) for image_id in np.asarray(query_ids).tolist() if int(image_id) not in index]
    if missing:
        raise KeyError(f"{len(missing)} ids are missing from the semantic bundle, e.g. {missing[:5]}")
    return np.asarray([index[int(image_id)] for image_id in np.asarray(query_ids).tolist()], dtype=np.int64)
