# app/models/preprocessing/metadata_utils.py
import os
import json
import pandas as pd  # pyright: ignore[reportMissingImports]
from typing import Tuple, List, Dict, Optional
from sklearn.model_selection import train_test_split  # pyright: ignore[reportMissingImports]

def load_metadata_csv(path: str) -> pd.DataFrame:
    """Load metadata CSV into DataFrame. Raises if file missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    return df

def load_metadata_json(path: str) -> pd.DataFrame:
    """Load metadata JSON (list of objects) into DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        data = json.load(f)
    return pd.DataFrame(data)

def validate_metadata(df: pd.DataFrame, required_columns: List[str]) -> Tuple[bool, List[str]]:
    """Check required columns exist and report missing ones."""
    missing = [c for c in required_columns if c not in df.columns]
    return (len(missing) == 0), missing

def map_filenames(df: pd.DataFrame, image_dir: str, filename_col: str = "filename") -> pd.DataFrame:
    """
    Ensure filenames are absolute paths and exist. Adds 'filepath' column.
    Rows with missing files are dropped and returned.
    """
    def _abs_path(fname):
        return os.path.join(image_dir, fname) if not os.path.isabs(fname) else fname

    df = df.copy()
    df["filepath"] = df[filename_col].apply(_abs_path)
    exists_mask = df["filepath"].apply(os.path.exists)
    missing_files = df.loc[~exists_mask, "filepath"].tolist()
    df = df.loc[exists_mask].reset_index(drop=True)
    return df, missing_files

def compute_class_distribution(df: pd.DataFrame, class_col: str = "label") -> Dict[str, int]:
    """Return counts per class label."""
    return df[class_col].value_counts().to_dict()

def create_train_val_split(df: pd.DataFrame,
                           label_col: str = "label",
                           test_size: float = 0.2,
                           random_state: int = 42,
                           stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return train and validation DataFrames. Uses stratified split when possible."""
    if stratify and df[label_col].nunique() > 1:
        train, val = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df[label_col])
    else:
        train, val = train_test_split(df, test_size=test_size, random_state=random_state)
    return train.reset_index(drop=True), val.reset_index(drop=True)

def save_metadata(df: pd.DataFrame, path: str) -> None:
    """Save DataFrame to CSV, creating parent dir if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)

def load_or_build_metadata(image_dir: str,
                           csv_path: Optional[str] = None,
                           filename_col: str = "filename",
                           label_col: str = "label") -> pd.DataFrame:
    """
    If csv_path exists, load and map filenames. Otherwise scan image_dir for class subfolders
    and build a DataFrame with filename and label columns.
    """
    if csv_path and os.path.exists(csv_path):
        df = load_metadata_csv(csv_path)
        df, missing = map_filenames(df, image_dir, filename_col=filename_col)
        return df
    # Build from directory structure: image_dir/class_name/*.jpg
    rows = []
    for class_name in sorted(os.listdir(image_dir)):
        class_dir = os.path.join(image_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append({filename_col: fname, label_col: class_name, "filepath": os.path.join(class_dir, fname)})
    df = pd.DataFrame(rows)
    return df

def balance_classes(df: pd.DataFrame, label_col: str = "label", max_per_class: Optional[int] = None) -> pd.DataFrame:
    """
    Optionally downsample classes to max_per_class. If max_per_class is None, returns original df.
    """
    if max_per_class is None:
        return df
    frames = []
    for label, group in df.groupby(label_col):
        if len(group) > max_per_class:
            frames.append(group.sample(n=max_per_class, random_state=42))
        else:
            frames.append(group)
    return pd.concat(frames).reset_index(drop=True)