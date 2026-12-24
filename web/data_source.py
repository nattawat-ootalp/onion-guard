"""
Data layer for the OnionGuard web app.

Everything the web pages need is behind the DataSource interface, so the
Flask app never reads a CSV path or a Supabase table directly.
LocalFileDataSource reads data/*.csv and reports/*; SupabaseDataSource
extends it and takes the scan records from the database instead.
get_data_source() picks between them on whether credentials are present, so
development works offline and a database outage degrades rather than fails.

Every method returns plain Python dicts/lists (never a DataFrame), because
that's the shape a Supabase client would return too. Keeping the return
contract database-shaped now is what makes the later swap mechanical.
"""
import csv
from abc import ABC, abstractmethod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

# Feature columns surfaced in the /samples table. Deliberately a short list
# of the ones Phase 3 found most important — features.csv has 46, which is
# unreadable in a table. Add/remove freely; templates render whatever is here.
# One photo is taken per head, so each _viewmax equals its _viewmean and only
# the latter is listed.
TABLE_FEATURE_COLUMNS = [
    ("n_small_sharp_blobs_viewmean", "จุดเล็กคมชัด", 0),
    ("cluster_density_viewmean", "ความหนาแน่นกลุ่มจุด", 4),
    ("n_large_blotches_viewmean", "ปื้นใหญ่", 0),
    ("texture_viewmean", "พื้นผิว", 4),
]


def _read_csv_dicts(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class DataSource(ABC):
    """Read contract for every page. A Supabase implementation only needs
    to satisfy these methods."""

    @abstractmethod
    def get_samples(self):
        """One dict per head: sample_code, compactdry (ground truth, may be
        None once real unlabelled scans exist), pred_label, pred_proba, and
        the TABLE_FEATURE_COLUMNS values."""

    @abstractmethod
    def get_cv_predictions(self):
        """{sample_code: {"pred_label", "pred_proba"}} from cross-validation.

        Kept apart from get_samples, whose pred_* is whatever the deployed
        model said at scan time. For a head the model was trained on, that
        number is not a test of anything; this one is."""

    @abstractmethod
    def get_dataset_stats(self, crop="onion"):
        """Class counts / balance for /dataset, for one crop's training set."""

    @abstractmethod
    def get_model_metrics(self):
        """Per-fold + mean/SD metrics and confusion matrix for /model."""

    @abstractmethod
    def get_model_info(self):
        """Hyperparameters, threshold, feature count from model_config.json."""

    @abstractmethod
    def is_mock_data(self):
        """True while the dataset is synthetic — drives the warning banner
        shown on every page."""


class LocalFileDataSource(DataSource):
    """Reads the artifacts the Phase 1-4 scripts already write to disk."""

    def __init__(self, data_dir=DATA_DIR, reports_dir=REPORTS_DIR, models_dir=MODELS_DIR):
        self.data_dir = Path(data_dir)
        self.reports_dir = Path(reports_dir)
        self.models_dir = Path(models_dir)

    def get_samples(self):
        features = _read_csv_dicts(self.data_dir / "features.csv")
        oof = {r["sample_code"]: r for r in _read_csv_dicts(self.reports_dir / "phase3_oof_predictions.csv")}

        samples = []
        for row in features:
            code = row["sample_code"]
            pred = oof.get(code)
            truth_raw = row.get("compactdry", "")
            entry = {
                "sample_code": code,
                # The local CSV set predates the garlic work and holds shallots only.
                "crop": "onion",
                "compactdry": int(truth_raw) if truth_raw not in ("", None) else None,
                "pred_label": int(pred["y_pred"]) if pred else None,
                "pred_proba": _to_float(pred["y_proba"]) if pred else None,
                "features": {},
            }
            # Agreement flag drives the "ตรงกัน / ไม่ตรงกัน" column; None when
            # either side is missing rather than silently counting as a match.
            if entry["compactdry"] is not None and entry["pred_label"] is not None:
                entry["correct"] = entry["compactdry"] == entry["pred_label"]
            else:
                entry["correct"] = None

            for col, _label, _places in TABLE_FEATURE_COLUMNS:
                # features.csv drops the _viewmean suffix when there is one view.
                entry["features"][col] = _to_float(row.get(col, row.get(col.removesuffix("_viewmean"))))
            samples.append(entry)
        return samples

    def get_cv_predictions(self):
        rows = _read_csv_dicts(self.reports_dir / "phase3_oof_predictions.csv")
        return {r["sample_code"]: {"pred_label": int(r["y_pred"]),
                                   "pred_proba": _to_float(r["y_proba"])}
                for r in rows}

    def _count_images(self, crop):
        """How many source photos back the dataset.

        Counts the local images/ folder, which held the generated set. Real
        photos are not stored locally — they go to Supabase Storage on upload
        — so SupabaseDataSource overrides this. Returning the local count here
        keeps this class usable on its own without pretending to know about a
        database it has no handle on.
        """
        images_dir = ROOT / "images"
        return len(list(images_dir.glob("*.png"))) if images_dir.exists() else 0

    def get_dataset_stats(self, crop="onion"):
        # Stats describe the training set of ONE model, so they are counted
        # per crop. Without this, storing garlic scans would silently inflate
        # the shallot dataset's sample count and shift its class balance —
        # numbers the report quotes.
        samples = [s for s in self.get_samples() if s.get("crop", "onion") == crop]
        total = len(samples)
        n_pos = sum(1 for s in samples if s["compactdry"] == 1)
        n_neg = sum(1 for s in samples if s["compactdry"] == 0)
        n_unlabelled = sum(1 for s in samples if s["compactdry"] is None)

        n_views = self._count_images(crop)

        labelled = n_pos + n_neg
        return {
            "total_samples": total,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "n_unlabelled": n_unlabelled,
            "pct_positive": (n_pos / labelled * 100) if labelled else 0.0,
            "pct_negative": (n_neg / labelled * 100) if labelled else 0.0,
            # Ratio of the smaller class to the larger; 1.0 = perfectly balanced.
            "balance_ratio": (min(n_pos, n_neg) / max(n_pos, n_neg)) if max(n_pos, n_neg) else 0.0,
            "n_images": n_views,
            "n_views_per_sample": (n_views // total) if total else 0,
        }

    def get_model_metrics(self):
        folds = _read_csv_dicts(self.reports_dir / "phase3_cv_fold_metrics.csv")
        metric_keys = ["accuracy", "precision", "recall", "specificity", "f1", "kappa"]

        fold_rows, summary = [], {}
        for r in folds:
            fold_rows.append({
                "fold": int(_to_float(r.get("fold"))),
                "n_train": int(_to_float(r.get("n_train"))),
                "n_test": int(_to_float(r.get("n_test"))),
                "oob_score": _to_float(r.get("oob_score")),
                **{k: _to_float(r.get(k)) for k in metric_keys},
            })

        for k in metric_keys:
            vals = [f[k] for f in fold_rows]
            if vals:
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / len(vals)
                summary[k] = {"mean": mean, "sd": var ** 0.5}
            else:
                summary[k] = {"mean": 0.0, "sd": 0.0}

        # Confusion matrix rebuilt from OOF predictions rather than parsed out
        # of the PNG, so the numbers on the page are real data, not a caption.
        oof = _read_csv_dicts(self.reports_dir / "phase3_oof_predictions.csv")
        tn = sum(1 for r in oof if r["y_true"] == "0" and r["y_pred"] == "0")
        fp = sum(1 for r in oof if r["y_true"] == "0" and r["y_pred"] == "1")
        fn = sum(1 for r in oof if r["y_true"] == "1" and r["y_pred"] == "0")
        tp = sum(1 for r in oof if r["y_true"] == "1" and r["y_pred"] == "1")

        importance = _read_csv_dicts(self.reports_dir / "phase3_feature_importance.csv")
        top_features = [
            {"feature": r["feature"], "importance": _to_float(r["mean_importance"])}
            for r in importance[:12]
        ]

        return {
            "folds": fold_rows,
            "summary": summary,
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "top_features": top_features,
            "n_folds": len(fold_rows),
        }

    def get_model_info(self):
        import json
        path = self.models_dir / "model_config.json"
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        return {
            "decision_threshold": cfg.get("decision_threshold"),
            "n_features": len(cfg.get("feature_names", [])),
            "best_params": cfg.get("best_params", {}),
            "model_type": cfg.get("model_type"),
            "random_seed": cfg.get("random_seed"),
            # None for models that do not bag (gradient_boosting).
            "oob_score": cfg.get("oob_score"),
            "trained_on_n_samples": cfg.get("trained_on_n_samples"),
        }

    def is_mock_data(self):
        """Always False now: the dataset is 60 real photographed heads.

        The check survives as a file test rather than a hardcoded False so the
        "mock data" badge comes back on its own if anyone ever regenerates a
        synthetic set. The generator itself was removed once real photos
        replaced it (see git history for src/generate_mock_data.py)."""
        return (self.data_dir / "mock_metadata.csv").exists()


class SupabaseDataSource(LocalFileDataSource):
    """Scan records come from Supabase; model metrics stay on disk.

    Deliberately extends the local source rather than replacing it. The scan
    table is the thing that must be shared and durable, but model metrics and
    the ROC/confusion figures are products of a training run that lives with
    the code — copying them into a database would only add a way for the two
    to disagree about which model is deployed.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from supabase_client import SupabaseClient
        self.client = SupabaseClient()

    def get_samples(self):
        rows = self.client.select(
            "scans",
            columns="sample_code,crop,captured_at,pred_label,pred_conf,pred_proba,"
                    "features,compactdry_truth,ood_status,borderline",
            order="captured_at.desc",
        )
        samples = []
        for r in rows:
            truth = r.get("compactdry_truth")
            pred = r.get("pred_label")
            entry = {
                "sample_code": r["sample_code"],
                # Rows written before the crop column existed are shallots.
                "crop": r.get("crop") or "onion",
                "compactdry": int(truth) if truth is not None else None,
                "pred_label": int(pred) if pred is not None else None,
                "pred_proba": r.get("pred_proba"),
                "features": {},
                # None (not False) when either side is missing — an unlabelled
                # scan is not a wrong prediction.
                "correct": (int(truth) == int(pred)) if truth is not None and pred is not None else None,
            }
            feats = r.get("features") or {}
            for col, _label, _places in TABLE_FEATURE_COLUMNS:
                entry["features"][col] = _to_float(feats.get(col))
            samples.append(entry)
        return samples

    def _count_images(self, crop):
        """One stored UV photo per scan row, counted from the rows themselves.

        The local images/ folder the parent counts held the generated set and
        is gone; real uploads live in Supabase Storage. Counting rows that
        actually carry an image_path avoids claiming a photo exists for a scan
        whose upload failed.
        """
        try:
            rows = self.client.select("scans", columns="crop,image_path")
        except Exception:  # noqa: BLE001 - a stat is never worth a 500
            return 0
        # Rows written before the crop column existed are shallots.
        return sum(1 for r in rows if r.get("image_path") and (r.get("crop") or "onion") == crop)

    def is_mock_data(self):
        """Mock while the deployed model was trained on generated images.
        Real scans arriving in Supabase do not change what the model learned
        from, so this still keys off the training artefacts on disk."""
        return super().is_mock_data()


def get_data_source():
    """Single place the app resolves its backend.

    Uses Supabase when credentials are present and reachable, otherwise falls
    back to local CSVs so development works with no network and a missing
    database never takes the whole app down.
    """
    import os
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from supabase_client import load_env
        load_env()
    except Exception:  # noqa: BLE001
        return LocalFileDataSource()

    if not os.environ.get("SUPABASE_URL"):
        return LocalFileDataSource()
    try:
        return SupabaseDataSource()
    except Exception as exc:  # noqa: BLE001
        print(f"[data_source] ใช้ Supabase ไม่ได้ ({exc}) — กลับไปใช้ไฟล์ในเครื่อง")
        return LocalFileDataSource()
