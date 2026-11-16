"""BIRDSAI dataset parser, metadata extractor, and statistical profiling.

Reference:
    Bondi et al., "BIRDSAI: A Dataset for Detection and Tracking in Aerial Thermal
    Infrared Videos", WACV 2020.
    SPEC.md §4 (Data and detector).
"""

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import JpegImagePlugin

from asg.data.sources import load_source_lookup

# Class definitions from BIRDSAI / data.yaml
CLASS_NAMES = {
    0: "dog",
    1: "elephant",
    2: "giraffe",
    3: "human",
    4: "lion",
}

# Role mapping per SPEC §4: humans are threat evidence, animals are target value
CLASS_ROLES = {
    "human": "threat",
    "elephant": "target_value",
    "lion": "target_value",
    "giraffe": "target_value",
    "dog": "target_value",
}


def parse_filename(filename: str, source_lookup: dict[str, str] | None = None) -> dict[str, Any]:
    """Parse BIRDSAI / Roboflow image filename into structural components.

    Example filename format:
        0000000010_0000000000_0000000001_jpg.rf.5152da802e6c06cb934559ef9f2c6348.jpg
    """
    stem = filename.replace(".jpg", "").replace(".png", "")
    parts = stem.split("_")

    seq_id = parts[0] if len(parts) > 0 else "unknown"
    subseq_part = parts[1] if len(parts) > 1 else "0000000000"
    subseq_id = f"{seq_id}_{subseq_part}"
    frame_part = parts[2] if len(parts) > 2 else "0"

    lookup = load_source_lookup() if source_lookup is None else source_lookup
    source_type = lookup.get(seq_id, "unknown")
    is_synthetic = source_type == "synthetic" if source_type != "unknown" else None

    return {
        "sequence_id": seq_id,
        "subsequence_id": subseq_id,
        "frame_id": frame_part,
        "is_synthetic": is_synthetic,
        "source_type": source_type,
    }


def load_dataset_records(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse entire dataset directory into image-level and annotation-level DataFrames.

    Args:
        dataset_dir: Path to dataset root directory containing train/valid/test folders.

    Returns:
        tuple of (images_df, annotations_df).
    """
    image_rows = []
    annotation_rows = []
    source_lookup = load_source_lookup()

    for split_name in ["train", "valid", "test"]:
        images_dir = dataset_dir / split_name / "images"
        labels_dir = dataset_dir / split_name / "labels"

        if not images_dir.exists():
            continue

        for img_path in sorted(images_dir.glob("*.jpg")):
            parsed = parse_filename(img_path.name, source_lookup)
            lbl_path = labels_dir / f"{img_path.stem}.txt"

            # Corrupt inputs must fail; guessed dimensions fabricate object areas.
            try:
                # The dataset resolver accepts JPG only. The explicit decoder also
                # avoids the detector SDK's global Image.open HEIF auto-installer.
                with JpegImagePlugin.JpegImageFile(img_path) as im:
                    img_width, img_height = im.size
            except (OSError, SyntaxError, ValueError) as exc:
                raise ValueError(f"Invalid JPEG input: {img_path}") from exc

            num_boxes = 0
            if lbl_path.exists():
                with open(lbl_path, encoding="utf-8") as f:
                    for line in f:
                        line_str = line.strip()
                        if not line_str:
                            continue
                        parts = line_str.split()
                        cls_id = int(parts[0])
                        cx, cy, w, h = (float(v) for v in parts[1:5])

                        # Bounding box pixel dimensions and area
                        bw_px = w * img_width
                        bh_px = h * img_height
                        area_px = bw_px * bh_px

                        # Size categorization following COCO standard:
                        # small: area < 32^2 (1024), medium: 32^2 <= area < 96^2 (9216), large: >= 96^2
                        if area_px < 1024:
                            size_cat = "small"
                        elif area_px < 9216:
                            size_cat = "medium"
                        else:
                            size_cat = "large"

                        cls_name = CLASS_NAMES.get(cls_id, f"unknown_{cls_id}")
                        role = CLASS_ROLES.get(cls_name, "unknown")

                        annotation_rows.append(
                            {
                                "image_name": img_path.name,
                                "split_original": split_name,
                                "sequence_id": parsed["sequence_id"],
                                "subsequence_id": parsed["subsequence_id"],
                                "frame_id": parsed["frame_id"],
                                "is_synthetic": parsed["is_synthetic"],
                                "source_type": parsed["source_type"],
                                "class_id": cls_id,
                                "class_name": cls_name,
                                "role": role,
                                "cx": cx,
                                "cy": cy,
                                "w": w,
                                "h": h,
                                "area_px": area_px,
                                "size_category": size_cat,
                            }
                        )
                        num_boxes += 1

            image_rows.append(
                {
                    "image_path": str(img_path.resolve()),
                    "image_name": img_path.name,
                    "split_original": split_name,
                    "sequence_id": parsed["sequence_id"],
                    "subsequence_id": parsed["subsequence_id"],
                    "frame_id": parsed["frame_id"],
                    "is_synthetic": parsed["is_synthetic"],
                    "source_type": parsed["source_type"],
                    "num_annotations": num_boxes,
                    "width": img_width,
                    "height": img_height,
                }
            )

    images_df = pd.DataFrame(image_rows)
    annotations_df = pd.DataFrame(annotation_rows)
    return images_df, annotations_df


def compute_dataset_statistics(
    images_df: pd.DataFrame, annotations_df: pd.DataFrame
) -> dict[str, Any]:
    """Compute measured, empirical dataset statistics per SPEC §4."""
    total_images = len(images_df)
    total_annotations = len(annotations_df)

    # Sequence counts
    unique_seqs = sorted(images_df["sequence_id"].unique().tolist())
    num_sequences = len(unique_seqs)

    # Class breakdown
    class_counts = (
        annotations_df["class_name"].value_counts().to_dict() if not annotations_df.empty else {}
    )

    # Object size breakdown
    size_counts = (
        annotations_df["size_category"].value_counts().to_dict() if not annotations_df.empty else {}
    )

    # Source breakdown (real vs synthetic)
    images_by_source = images_df["source_type"].value_counts().to_dict()
    annotations_by_source = (
        annotations_df["source_type"].value_counts().to_dict() if not annotations_df.empty else {}
    )

    # Images with vs without detections (background frames)
    background_images = int((images_df["num_annotations"] == 0).sum())
    annotated_images = total_images - background_images

    return {
        "total_images": total_images,
        "total_annotations": total_annotations,
        "num_sequences": num_sequences,
        "unique_sequences": unique_seqs,
        "background_images": background_images,
        "annotated_images": annotated_images,
        "class_counts": class_counts,
        "size_distribution": size_counts,
        "images_by_source": images_by_source,
        "annotations_by_source": annotations_by_source,
    }
