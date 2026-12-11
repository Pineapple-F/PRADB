from __future__ import annotations

import os
import pandas as pd
import glob
from collections import defaultdict
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.model_selection import train_test_split
import numpy as np
from prettytable import PrettyTable
import math
import argparse

import lib.utils as utils


def resolve_dataset_path(data_root: str, dataset: str) -> str:
    if os.path.isabs(data_root):
        base = data_root
    else:
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", data_root))

    candidates = [
        dataset,
        dataset.lower(),
        dataset.upper(),
        dataset.capitalize(),
        dataset.replace("_", "-"),
        dataset.replace("-", "_"),
    ]
    for name in candidates:
        path = os.path.join(base, name)
        if os.path.exists(path):
            return path

    if os.path.isdir(base):
        target = dataset.lower()
        for entry in os.listdir(base):
            if entry.lower() == target:
                return os.path.join(base, entry)

    return os.path.join(base, dataset)


def resolve_record_csv(dataset_root: str, rec: str | None) -> str:
    processed_path = (
        os.path.join(dataset_root, "processed", rec, "time_series.csv")
        if rec is not None
        else os.path.join(dataset_root, "processed")
    )
    if rec is not None and os.path.isfile(processed_path):
        return processed_path

    direct_record_path = (
        os.path.join(dataset_root, rec, "time_series.csv")
        if rec is not None
        else os.path.join(dataset_root, "time_series.csv")
    )
    if os.path.isfile(direct_record_path):
        return direct_record_path

    flat_path = os.path.join(dataset_root, "time_series.csv")
    if os.path.isfile(flat_path):
        return flat_path

    raise FileNotFoundError(
        f"Could not find a time_series.csv for record={rec!r} under '{dataset_root}'"
    )


class ChunkedTimeSeriesDataset(Dataset):
    """
    Dataset for irregular time series that optionally includes precomputed text embeddings.

    Standard project datasets use either:
    - oot/processed/<record_id>/time_series.csv
    - oot/time_series.csv

    GraFITi benchmark datasets use processed .pt files and are adapted here:
    - ushcn/processed/ushcn.pt
    - PhysioNet/processed/set-{a,b,c}_{quant}.pt
    """

    UNIT_SECONDS = {
        "seconds": 1.0,
        "minutes": 60.0,
        "hours": 3600.0,
        "days": 86400.0,
        "weeks": 604800.0,
    }

    def __init__(
        self,
        root: str,
        history: int,
        pred_window: int,
        stride: int,
        device: torch.device = torch.device("cpu"),
        time_unit: str = "days",
        unit_scale: float | None = None,
        normalize: bool = True,
        enable_text: bool = False,
        use_text_embeddings: bool = False,
        llm_model_fusion: str | None = None,
        llm_layers_fusion: int | None = None,
        max_length: int = 1024,
        args: argparse.Namespace | None = None,
    ):
        super().__init__()
        self.history = history
        self.pred_window = pred_window
        self.stride = stride
        self.device = device
        self.normalize = normalize
        self.enable_text = enable_text
        self.use_text_embeddings = use_text_embeddings
        self.llm_model_fusion = llm_model_fusion
        self.llm_layers_fusion = llm_layers_fusion
        self.dataset_name = (
            getattr(args, "dataset", "") if isinstance(args, argparse.Namespace) else ""
        ).lower()
        self._physionet_quantization = (
            getattr(args, "physionet_quantization", 0.0)
            if isinstance(args, argparse.Namespace)
            else 0.0
        )
        self.use_paired_imputed_history = bool(
            getattr(args, "use_paired_imputed_history", False)
            if isinstance(args, argparse.Namespace)
            else False
        )
        self.paired_imputed_data_root = (
            getattr(args, "paired_imputed_data_root", None)
            if isinstance(args, argparse.Namespace)
            else None
        )

        if time_unit == "custom":
            if unit_scale is None:
                raise ValueError("Must set unit_scale when time_unit='custom'")
            self._sec_per_unit = float(unit_scale)
        else:
            try:
                self._sec_per_unit = self.UNIT_SECONDS[time_unit]
            except KeyError as exc:
                raise ValueError(f"Unknown time_unit '{time_unit}'") from exc

        raw_data = self._load_grafiti_raw_data(root, device)
        if raw_data is None:
            if self.use_paired_imputed_history:
                raw_data = self._load_paired_standard_raw_data(
                    root=root,
                    device=device,
                    use_text_embeddings=use_text_embeddings,
                    llm_model_fusion=llm_model_fusion,
                    llm_layers_fusion=llm_layers_fusion,
                    max_length=max_length,
                    args=args,
                )
            else:
                raw_data = self._load_standard_raw_data(
                    root=root,
                    device=device,
                    use_text_embeddings=use_text_embeddings,
                    llm_model_fusion=llm_model_fusion,
                    llm_layers_fusion=llm_layers_fusion,
                    max_length=max_length,
                    args=args,
                )

        total = history + pred_window
        chunks: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, list]] = []
        text_missing_records: list[tuple[str, int, int]] = []
        for item in raw_data:
            paired_mode = len(item) == 9
            if paired_mode:
                (
                    rec,
                    tt,
                    vals,
                    mask,
                    record_texts,
                    imp_tt,
                    imp_vals,
                    imp_mask,
                    imp_origin_mask,
                ) = item
            else:
                rec, tt, vals, mask, record_texts = item
            t_max = tt.max().item()
            st = tt.min().item()
            cnt = 0
            candidate_count = 0
            drop_count = 0
            while st + total <= t_max:
                idx = (((tt >= st) & (tt < st + total)).nonzero(as_tuple=False).squeeze(1))
                if idx.numel() >= 2:
                    sub_tt_orig = tt[idx] - st
                    sub_vals_orig = vals[idx]
                    sub_mask_orig = mask[idx]

                    hist_mask = sub_mask_orig[sub_tt_orig < history]
                    pred_mask = sub_mask_orig[sub_tt_orig >= history]
                    if hist_mask.sum() == 0 or pred_mask.sum() == 0:
                        st += stride
                        continue

                    if sub_mask_orig.sum() == 0:
                        raise ValueError(f"Sub mask for {rec} is all zeros")

                    if paired_mode:
                        imp_hist_idx = (
                            ((imp_tt >= st) & (imp_tt < st + history))
                            .nonzero(as_tuple=False)
                            .squeeze(1)
                        )
                        orig_pred_idx = (
                            ((tt >= st + history) & (tt < st + total))
                            .nonzero(as_tuple=False)
                            .squeeze(1)
                        )
                        imp_future_idx = (
                            ((imp_tt >= st + history) & (imp_tt < st + total))
                            .nonzero(as_tuple=False)
                            .squeeze(1)
                        )
                        if (
                            imp_hist_idx.numel() == 0
                            or orig_pred_idx.numel() == 0
                            or imp_future_idx.numel() == 0
                        ):
                            st += stride
                            continue

                        sub_tt = torch.cat(
                            [imp_tt[imp_hist_idx] - st, tt[orig_pred_idx] - st], dim=0
                        )
                        sub_vals = torch.cat(
                            [imp_vals[imp_hist_idx], vals[orig_pred_idx]], dim=0
                        )
                        sub_mask = torch.cat(
                            [imp_mask[imp_hist_idx], mask[orig_pred_idx]], dim=0
                        )
                        sub_origin_mask = torch.cat(
                            [imp_origin_mask[imp_hist_idx], mask[orig_pred_idx]], dim=0
                        )
                        sub_train_tt = imp_tt[imp_future_idx] - st
                        sub_train_vals = imp_vals[imp_future_idx]
                        sub_train_mask = imp_mask[imp_future_idx]
                    else:
                        sub_tt = sub_tt_orig
                        sub_vals = sub_vals_orig
                        sub_mask = sub_mask_orig
                        sub_origin_mask = sub_mask_orig
                        sub_train_tt = None
                        sub_train_vals = None
                        sub_train_mask = None

                    hist_end = st + history
                    selected = [
                        (t - st, payload)
                        for (t, payload) in record_texts
                        if st <= t < hist_end
                    ]
                    candidate_count += 1
                    chunk_id = f"{rec}_chunk{cnt}"

                    if enable_text and len(selected) == 0:
                        drop_count += 1

                    cnt += 1
                    if enable_text:
                        if paired_mode:
                            chunks.append(
                                (
                                    chunk_id,
                                    sub_tt,
                                    sub_vals,
                                    sub_mask,
                                    selected,
                                    sub_origin_mask,
                                    sub_train_tt,
                                    sub_train_vals,
                                    sub_train_mask,
                                )
                            )
                        else:
                            chunks.append((chunk_id, sub_tt, sub_vals, sub_mask, selected, sub_origin_mask))
                    else:
                        if paired_mode:
                            chunks.append(
                                (
                                    chunk_id,
                                    sub_tt,
                                    sub_vals,
                                    sub_mask,
                                    [],
                                    sub_origin_mask,
                                    sub_train_tt,
                                    sub_train_vals,
                                    sub_train_mask,
                                )
                            )
                        else:
                            chunks.append((chunk_id, sub_tt, sub_vals, sub_mask, [], sub_origin_mask))
                st += stride

            missing_ratio = drop_count / candidate_count if candidate_count else 0.0
            print(
                f"Record {rec}: {cnt} chunks created, {drop_count} without text ({missing_ratio:.2%})"
            )
            if enable_text and drop_count > 0:
                text_missing_records.append((rec, cnt, drop_count))

        if not chunks:
            if enable_text and text_missing_records:
                summary = ", ".join(
                    f"{rec}: chunks {kept}, without text {missing}"
                    for rec, kept, missing in text_missing_records[:5]
                )
                raise RuntimeError(
                    "No chunks created. "
                    f"Examples: {summary}"
                )
            raise RuntimeError("No chunks created; check history/pred_window/stride")
        self.chunks = chunks

    def _normalize_vals(self, vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not self.normalize:
            return torch.nan_to_num(vals)

        vals = vals.clone()
        for d in range(vals.size(-1)):
            observed = mask[:, d] > 0
            if not observed.any():
                continue
            col = vals[observed, d]
            mean = col.mean()
            std = col.std(unbiased=False)
            if std > 0:
                vals[observed, d] = (col - mean) / std
            else:
                vals[observed, d] = col - mean
        return torch.nan_to_num(vals)

    def _load_grafiti_raw_data(
        self, root: str, device: torch.device
    ) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, list]] | None:
        processed_dir = os.path.join(root, "processed")

        if self.dataset_name == "ushcn":
            pt_path = os.path.join(processed_dir, "ushcn.pt")
            if not os.path.isfile(pt_path):
                return None
            records = torch.load(pt_path, map_location="cpu")
            raw_data = []
            for rec_id, tt, vals, mask in records:
                tt = tt.to(device=device, dtype=torch.float32)
                vals = vals.to(device=device, dtype=torch.float32)
                mask = mask.to(device=device, dtype=torch.float32)
                vals = self._normalize_vals(vals, mask)
                raw_data.append((str(rec_id), tt, vals, mask, []))
            return raw_data

        if self.dataset_name in {"physionet", "physionet2012"}:
            suffix = str(self._physionet_quantization)
            pt_files = [f"set-a_{suffix}.pt", f"set-b_{suffix}.pt", f"set-c_{suffix}.pt"]
            if not all(os.path.isfile(os.path.join(processed_dir, f)) for f in pt_files):
                return None
            raw_data = []
            for pt_name in pt_files:
                split_name = os.path.splitext(pt_name)[0]
                records = torch.load(os.path.join(processed_dir, pt_name), map_location="cpu")
                for rec_id, tt, vals, mask in records:
                    tt = tt.to(device=device, dtype=torch.float32)
                    vals = vals.to(device=device, dtype=torch.float32)
                    mask = mask.to(device=device, dtype=torch.float32)
                    vals = self._normalize_vals(vals, mask)
                    raw_data.append((f"{split_name}:{rec_id}", tt, vals, mask, []))
            return raw_data

        return None

    def _load_standard_raw_data(
        self,
        root: str,
        device: torch.device,
        use_text_embeddings: bool,
        llm_model_fusion: str | None,
        llm_layers_fusion: int | None,
        max_length: int,
        args: argparse.Namespace | None,
    ) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, list]]:
        proc_dir = os.path.join(root, "processed")
        use_processed_layout = os.path.isdir(proc_dir)
        use_direct_record_layout = False

        if use_processed_layout:
            rec_ids = sorted(
                d for d in os.listdir(proc_dir) if os.path.isdir(os.path.join(proc_dir, d))
            )
        else:
            flat_ts_path = os.path.join(root, "time_series.csv")
            if os.path.isfile(flat_ts_path):
                rec_ids = [None]
            else:
                direct_rec_ids = sorted(
                    d
                    for d in os.listdir(root)
                    if os.path.isdir(os.path.join(root, d))
                    and os.path.isfile(os.path.join(root, d, "time_series.csv"))
                )
                if not direct_rec_ids:
                    raise FileNotFoundError(
                        f"Could not find either '{proc_dir}', '{flat_ts_path}', "
                        f"or direct record folders under '{root}'"
                    )
                use_direct_record_layout = True
                rec_ids = direct_rec_ids

        if isinstance(args, argparse.Namespace) and getattr(args, "rec_ids", None) is not None:
            rec_ids = args.rec_ids

        raw_data = []
        for rec in rec_ids:
            if use_processed_layout:
                ts_path = os.path.join(proc_dir, rec, "time_series.csv")
                if not os.path.isfile(ts_path):
                    continue
            elif use_direct_record_layout:
                ts_path = os.path.join(root, rec, "time_series.csv")
                if not os.path.isfile(ts_path):
                    continue
            else:
                ts_path = os.path.join(root, "time_series.csv")

            df = pd.read_csv(ts_path)
            df["_ts_raw"] = pd.to_datetime(df["date_time"])
            df = df.sort_values("_ts_raw")

            feat_cols = [c for c in df.columns if c not in ("date_time", "record_id", "_ts_raw")]
            if isinstance(args, argparse.Namespace) and not hasattr(args, "variable_names"):
                args.variable_names = list(feat_cols)
            if self.normalize:
                df[feat_cols] = df[feat_cols].apply(
                    lambda col: (((col - col.mean()) / col.std()) if col.std() else (col - col.mean())),
                    axis=0,
                )

            secs = (df["_ts_raw"] - df["_ts_raw"].min()).dt.total_seconds()
            units = secs / self._sec_per_unit
            tt = torch.tensor(units.values, dtype=torch.float32, device=device)

            vals_np = df[feat_cols].values.astype("float32")
            mask_np = ~pd.isna(vals_np)
            vals = torch.nan_to_num(torch.tensor(vals_np, device=device))
            mask = torch.tensor(mask_np.astype("float32"), device=device)
            if mask.sum() == 0:
                raise ValueError(f"Mask for {rec} is all zeros")

            texts: list[tuple[float, object]] = []
            if use_text_embeddings and llm_model_fusion and self.enable_text and use_processed_layout:
                fname = (
                    f"text_embeddings_model={llm_model_fusion}"
                    f"_layers={llm_layers_fusion or 'full'}"
                    f"_maxlen={max_length}.pt"
                )
                path = os.path.join(proc_dir, rec, fname)
                if os.path.isfile(path):
                    data = torch.load(path, map_location=device)
                    emb = data["embeddings"]
                    if torch.isnan(emb).any():
                        raise ValueError("text embeddings contains NaN values.")
                    rel = data["rel_times"].to(device)
                    for i, t in enumerate(rel):
                        texts.append((t.item(), emb[i]))
                else:
                    raise FileNotFoundError(f"Missing text embeddings file: {path}")
            else:
                text_path = (
                    os.path.join(proc_dir, rec, "text.csv")
                    if use_processed_layout
                    else os.path.join(root, rec, "text.csv")
                    if use_direct_record_layout
                    else os.path.join(root, "text.csv")
                )
                if os.path.isfile(text_path):
                    tdf = pd.read_csv(text_path, parse_dates=["date_time"])
                    tdf = tdf.sort_values("date_time")
                    cols = [c for c in tdf.columns if c not in ("date_time", "record_id")]
                    if len(cols) != 1:
                        raise ValueError(f"{rec}: expected 1 text column, got {cols}")
                    text_col = cols[0]
                    base = df["_ts_raw"].min()
                    for _, row in tdf.iterrows():
                        txt = row[text_col]
                        if pd.isna(txt):
                            continue
                        t_rel = (row["date_time"] - base).total_seconds() / self._sec_per_unit
                        texts.append((t_rel, txt))

            rec_name = rec if rec is not None else str(df["record_id"].iloc[0])
            raw_data.append((rec_name, tt, vals, mask, texts))

        return raw_data

    def _load_paired_standard_raw_data(
        self,
        root: str,
        device: torch.device,
        use_text_embeddings: bool,
        llm_model_fusion: str | None,
        llm_layers_fusion: int | None,
        max_length: int,
        args: argparse.Namespace | None,
    ) -> list[tuple]:
        if not self.paired_imputed_data_root:
            raise ValueError(
                "use_paired_imputed_history=True requires paired_imputed_data_root to be set"
            )

        proc_dir = os.path.join(root, "processed")
        use_processed_layout = os.path.isdir(proc_dir)

        if use_processed_layout:
            rec_ids = sorted(
                d for d in os.listdir(proc_dir) if os.path.isdir(os.path.join(proc_dir, d))
            )
        else:
            flat_ts_path = os.path.join(root, "time_series.csv")
            if not os.path.isfile(flat_ts_path):
                raise FileNotFoundError(
                    f"Could not find either '{proc_dir}' or '{flat_ts_path}'"
                )
            rec_ids = [None]

        if isinstance(args, argparse.Namespace) and getattr(args, "rec_ids", None) is not None:
            rec_ids = args.rec_ids

        imputed_dataset_root = resolve_dataset_path(self.paired_imputed_data_root, getattr(args, "dataset", ""))
        raw_data = []

        for rec in rec_ids:
            ts_path = resolve_record_csv(root, rec)
            imputed_ts_path = resolve_record_csv(imputed_dataset_root, rec)

            df = pd.read_csv(ts_path)
            df["_ts_raw"] = pd.to_datetime(df["date_time"])
            df = df.sort_values("_ts_raw")

            imputed_df = pd.read_csv(imputed_ts_path)
            imputed_df["_ts_raw"] = pd.to_datetime(imputed_df["date_time"])
            imputed_df = imputed_df.sort_values("_ts_raw")

            feat_cols = [c for c in df.columns if c not in ("date_time", "record_id", "_ts_raw")]
            if isinstance(args, argparse.Namespace) and not hasattr(args, "variable_names"):
                args.variable_names = list(feat_cols)
            missing_cols = [c for c in feat_cols if c not in imputed_df.columns]
            if missing_cols:
                raise ValueError(
                    f"Imputed file {imputed_ts_path} is missing feature columns: {missing_cols}"
                )

            orig_stats = {}
            if self.normalize:
                for col in feat_cols:
                    mean = df[col].mean()
                    std = df[col].std()
                    orig_stats[col] = (mean, std)
                    if pd.notna(std) and std and std > 0:
                        df[col] = (df[col] - mean) / std
                        imputed_df[col] = (imputed_df[col] - mean) / std
                    else:
                        df[col] = df[col] - mean
                        imputed_df[col] = imputed_df[col] - mean

            base_time = df["_ts_raw"].min()
            secs = (df["_ts_raw"] - base_time).dt.total_seconds()
            units = secs / self._sec_per_unit
            tt = torch.tensor(units.values, dtype=torch.float32, device=device)

            imp_secs = (imputed_df["_ts_raw"] - base_time).dt.total_seconds()
            imp_units = imp_secs / self._sec_per_unit
            imp_tt = torch.tensor(imp_units.values, dtype=torch.float32, device=device)

            vals_np = df[feat_cols].values.astype("float32")
            mask_np = ~pd.isna(vals_np)
            vals = torch.nan_to_num(torch.tensor(vals_np, device=device))
            mask = torch.tensor(mask_np.astype("float32"), device=device)
            if mask.sum() == 0:
                raise ValueError(f"Mask for {rec} is all zeros")

            imp_vals_np = imputed_df[feat_cols].values.astype("float32")
            imp_mask_np = ~pd.isna(imp_vals_np)
            imp_vals = torch.nan_to_num(torch.tensor(imp_vals_np, device=device))
            imp_mask = torch.tensor(imp_mask_np.astype("float32"), device=device)

            origin_mask_df = pd.DataFrame(mask_np.astype("float32"), columns=feat_cols)
            origin_mask_df["_ts_raw"] = df["_ts_raw"].values
            imputed_with_origin = imputed_df[["_ts_raw"]].merge(
                origin_mask_df,
                on="_ts_raw",
                how="left",
            )
            imp_origin_mask_np = (
                imputed_with_origin[feat_cols].fillna(0.0).to_numpy(dtype="float32")
            )
            imp_origin_mask = torch.tensor(imp_origin_mask_np, device=device)

            texts: list[tuple[float, object]] = []
            if use_text_embeddings and llm_model_fusion and self.enable_text and use_processed_layout:
                fname = (
                    f"text_embeddings_model={llm_model_fusion}"
                    f"_layers={llm_layers_fusion or 'full'}"
                    f"_maxlen={max_length}.pt"
                )
                path = os.path.join(proc_dir, rec, fname)
                if os.path.isfile(path):
                    data = torch.load(path, map_location=device)
                    emb = data["embeddings"]
                    if torch.isnan(emb).any():
                        raise ValueError("text embeddings contains NaN values.")
                    rel = data["rel_times"].to(device)
                    for i, t in enumerate(rel):
                        texts.append((t.item(), emb[i]))
                else:
                    raise FileNotFoundError(f"Missing text embeddings file: {path}")
            else:
                text_path = (
                    os.path.join(proc_dir, rec, "text.csv")
                    if use_processed_layout
                    else os.path.join(root, "text.csv")
                )
                if os.path.isfile(text_path):
                    tdf = pd.read_csv(text_path, parse_dates=["date_time"])
                    tdf = tdf.sort_values("date_time")
                    cols = [c for c in tdf.columns if c not in ("date_time", "record_id")]
                    if len(cols) != 1:
                        raise ValueError(f"{rec}: expected 1 text column, got {cols}")
                    text_col = cols[0]
                    for _, row in tdf.iterrows():
                        txt = row[text_col]
                        if pd.isna(txt):
                            continue
                        t_rel = (row["date_time"] - base_time).total_seconds() / self._sec_per_unit
                        texts.append((t_rel, txt))

            rec_name = rec if rec is not None else str(df["record_id"].iloc[0])
            raw_data.append(
                (
                    rec_name,
                    tt,
                    vals,
                    mask,
                    texts,
                    imp_tt,
                    imp_vals,
                    imp_mask,
                    imp_origin_mask,
                )
            )

        return raw_data

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        return self.chunks[idx]

#####################################################################################################
# Collate Functions
#####################################################################################################


def variable_time_collate_fn(batch, args, time_max=None):
    observed_tp, observed_data, observed_mask = [], [], []
    origin_observed_mask = []
    predicted_tp, predicted_data, predicted_mask = [], [], []
    origin_predicted_mask = []
    train_predicted_tp, train_predicted_data, train_predicted_mask = [], [], []
    chunk_time_max = (
        time_max
        if time_max is not None
        else torch.tensor(args.history + args.pred_window).to(args.device)
    )
    for item in batch:
        _, tt, vals, mask = item[:4]
        origin_mask = item[4] if len(item) > 4 else mask
        hist_idx = torch.where(tt < args.history)[0]
        pred_idx = torch.where(tt >= args.history)[0]
        # print(tt, args.history)
        if mask[pred_idx].sum() == 0:
            raise Exception(tt, args.history)
            raise ValueError(
                f"Mask for batch is all zeros in collate_fn, predicted index: {pred_idx}"
            )
        observed_tp.append(tt[hist_idx])
        observed_data.append(vals[hist_idx])
        observed_mask.append(mask[hist_idx])
        origin_observed_mask.append(origin_mask[hist_idx])
        predicted_tp.append(tt[pred_idx])
        predicted_data.append(vals[pred_idx])
        predicted_mask.append(mask[pred_idx])
        origin_predicted_mask.append(origin_mask[pred_idx])
        if len(item) > 7:
            train_predicted_tp.append(item[5])
            train_predicted_data.append(item[6])
            train_predicted_mask.append(item[7])
    observed_tp = pad_sequence(observed_tp, batch_first=True, padding_value=0.0)
    observed_data = pad_sequence(observed_data, batch_first=True, padding_value=0.0)
    observed_mask = pad_sequence(observed_mask, batch_first=True, padding_value=0.0)
    origin_observed_mask = pad_sequence(origin_observed_mask, batch_first=True, padding_value=0.0)
    predicted_tp = pad_sequence(predicted_tp, batch_first=True, padding_value=0.0)
    predicted_data = pad_sequence(predicted_data, batch_first=True, padding_value=0.0)
    predicted_mask = pad_sequence(predicted_mask, batch_first=True, padding_value=0.0)
    origin_predicted_mask = pad_sequence(origin_predicted_mask, batch_first=True, padding_value=0.0)
    has_train_future = len(train_predicted_tp) == len(batch) and len(train_predicted_tp) > 0
    if has_train_future:
        train_predicted_tp = pad_sequence(train_predicted_tp, batch_first=True, padding_value=0.0)
        train_predicted_data = pad_sequence(train_predicted_data, batch_first=True, padding_value=0.0)
        train_predicted_mask = pad_sequence(train_predicted_mask, batch_first=True, padding_value=0.0)

    observed_tp = utils.normalize_masked_tp(
        observed_tp, att_min=0.0, att_max=chunk_time_max
    )
    predicted_tp = utils.normalize_masked_tp(
        predicted_tp, att_min=0.0, att_max=chunk_time_max
    )
    out = {
        "observed_data": observed_data,
        "observed_tp": observed_tp,
        "observed_mask": observed_mask,
        "origin_observed_mask": origin_observed_mask,
        "data_to_predict": predicted_data,
        "tp_to_predict": predicted_tp,
        "mask_predicted_data": predicted_mask,
        "origin_mask_predicted_data": origin_predicted_mask,
    }
    if has_train_future:
        out["train_tp_to_predict"] = utils.normalize_masked_tp(
            train_predicted_tp, att_min=0.0, att_max=chunk_time_max
        )
        out["train_data_to_predict"] = train_predicted_data
        out["train_mask_predicted_data"] = train_predicted_mask
    return out


def patch_variable_time_collate_fn(batch, args, time_max=None):
    if not batch:
        return None
    D = batch[0][2].shape[1]
    chunk_time_max = (
        time_max
        if time_max is not None
        else torch.tensor(args.history + args.pred_window).to(args.device)
    )
    obs_tps, obs_vals, obs_masks = [], [], []
    pred_tps, pred_vals, pred_masks = [], [], []
    for item in batch:
        _, tt, vals, mask = item[:4]
        hidx = torch.where(tt < args.history)[0]
        pidx = torch.where(tt >= args.history)[0]
        obs_tps.append(tt[hidx])
        obs_vals.append(vals[hidx])
        obs_masks.append(mask[hidx])
        pred_tps.append(tt[pidx])
        pred_vals.append(vals[pidx])
        pred_masks.append(mask[pidx])
    ptp = pad_sequence(pred_tps, batch_first=True, padding_value=0.0)
    pval = pad_sequence(pred_vals, batch_first=True, padding_value=0.0)
    pmask = pad_sequence(pred_masks, batch_first=True, padding_value=0.0)
    non_empty = [t for t in obs_tps if len(t) > 0]
    if non_empty:
        combined_tt, inv = torch.unique(
            torch.cat(non_empty), sorted=True, return_inverse=True
        )
        n_pts = len(combined_tt)
    else:
        combined_tt = torch.tensor([], device=args.device)
        inv = torch.tensor([], dtype=torch.long, device=args.device)
        n_pts = 0
    B = len(batch)
    combined_vals = torch.zeros(B, n_pts, D, device=args.device)
    combined_mask = torch.zeros(B, n_pts, D, device=args.device)
    offset = 0
    for i in range(B):
        tpi = obs_tps[i]
        if len(tpi) > 0:
            idxs = inv[offset : offset + len(tpi)]
            combined_vals[i, idxs] = obs_vals[i]
            combined_mask[i, idxs] = obs_masks[i]
            offset += len(tpi)
    norm_combined_tt = utils.normalize_masked_tp(
        combined_tt, att_min=0.0, att_max=chunk_time_max
    )
    norm_ptp = utils.normalize_masked_tp(ptp, att_min=0.0, att_max=chunk_time_max)
    unnorm_tt = combined_tt
    patch_indices = []
    patch_size = args.patch_size
    patch_stride = args.patch_stride
    for i in range(args.npatch):
        st = i * patch_stride
        ed = st + patch_size
        if i == args.npatch - 1:
            mask_idx = (unnorm_tt >= st) & (unnorm_tt < args.history)
        else:
            mask_idx = (unnorm_tt >= st) & (unnorm_tt < ed)
        patch_indices.append(torch.where(mask_idx)[0])
    data_dict = {
        "data": combined_vals,
        "time_steps": norm_combined_tt,
        "mask": combined_mask,
        "data_to_predict": pval,
        "tp_to_predict": norm_ptp,
        "mask_predicted_data": pmask,
    }
    return utils.split_and_patch_batch(data_dict, args, n_pts, patch_indices)


def variable_time_collate_fn_CRU(batch, args, time_max=None):
    """
    Collate function for CRU model.
    Differs from standard variable_time_collate_fn by not normalizing time points (observed_tp, tp_to_predict),
    as CRU might expect chunk-relative time steps directly.
    """
    observed_tp, observed_data, observed_mask = [], [], []
    origin_observed_mask = []
    predicted_tp, predicted_data, predicted_mask = [], [], []
    origin_predicted_mask = []
    train_predicted_tp, train_predicted_data, train_predicted_mask = [], [], []

    for item in batch:
        _, tt, vals, mask = item[:4]
        origin_mask = item[4] if len(item) > 4 else mask
        hist_idx = torch.where(tt < args.history)[0]
        pred_idx = torch.where(tt >= args.history)[0]

        observed_tp.append(tt[hist_idx])
        observed_data.append(vals[hist_idx])
        observed_mask.append(mask[hist_idx])
        origin_observed_mask.append(origin_mask[hist_idx])

        predicted_tp.append(tt[pred_idx])
        predicted_data.append(vals[pred_idx])
        predicted_mask.append(mask[pred_idx])
        origin_predicted_mask.append(origin_mask[pred_idx])
        if len(item) > 7:
            train_predicted_tp.append(item[5])
            train_predicted_data.append(item[6])
            train_predicted_mask.append(item[7])

    observed_tp = pad_sequence(observed_tp, batch_first=True, padding_value=0.0)
    observed_data = pad_sequence(observed_data, batch_first=True, padding_value=0.0)
    observed_mask = pad_sequence(observed_mask, batch_first=True, padding_value=0.0)
    origin_observed_mask = pad_sequence(origin_observed_mask, batch_first=True, padding_value=0.0)

    predicted_tp = pad_sequence(predicted_tp, batch_first=True, padding_value=0.0)
    predicted_data = pad_sequence(predicted_data, batch_first=True, padding_value=0.0)
    predicted_mask = pad_sequence(predicted_mask, batch_first=True, padding_value=0.0)
    origin_predicted_mask = pad_sequence(origin_predicted_mask, batch_first=True, padding_value=0.0)
    has_train_future = len(train_predicted_tp) == len(batch) and len(train_predicted_tp) > 0
    if has_train_future:
        train_predicted_tp = pad_sequence(train_predicted_tp, batch_first=True, padding_value=0.0)
        train_predicted_data = pad_sequence(train_predicted_data, batch_first=True, padding_value=0.0)
        train_predicted_mask = pad_sequence(train_predicted_mask, batch_first=True, padding_value=0.0)

    # Time point normalization is SKIPPED for CRU.
    # observed_tp and predicted_tp remain as chunk-relative time steps.

    out = {
        "observed_data": observed_data,
        "observed_tp": observed_tp,
        "observed_mask": observed_mask,
        "origin_observed_mask": origin_observed_mask,
        "data_to_predict": predicted_data,
        "tp_to_predict": predicted_tp,
        "mask_predicted_data": predicted_mask,
        "origin_mask_predicted_data": origin_predicted_mask,
    }
    if has_train_future:
        out["train_tp_to_predict"] = train_predicted_tp
        out["train_data_to_predict"] = train_predicted_data
        out["train_mask_predicted_data"] = train_predicted_mask
    return out


def variable_time_collate_fn_ODE(batch, args, time_max=None):
    """
    Collate for Latent ODE: returns per-batch data & masks plus a single 1D time vector
    that鈥檚 then split into observed vs. to-predict鈥攋ust like the old version, but with
    batch-size timestamps.
    """
    # 1) concatenate all raw timestamps
    all_tt = torch.cat([item[1] for item in batch])
    # 2) get unique sorted time axis & inverse indices
    combined_tt_raw, inverse_indices = torch.unique(
        all_tt, sorted=True, return_inverse=True
    )
    # 3) compute how many are in the 鈥渉istory鈥?window
    n_obs = torch.lt(combined_tt_raw, args.history).sum().item()

    B = len(batch)
    D = batch[0][2].size(-1)
    T = combined_tt_raw.size(0)

    # 4) scatter values & masks into a (B, T, D) grid
    combined_vals = torch.zeros(B, T, D, device=args.device)
    combined_mask = torch.zeros(B, T, D, device=args.device)
    offset = 0
    for b, item in enumerate(batch):
        _, tt, vals, mask = item[:4]
        L = tt.size(0)
        idx = inverse_indices[offset : offset + L]
        combined_vals[b, idx] = vals.to(args.device)
        combined_mask[b, idx] = mask.to(args.device)
        offset += L

    # 6) compute the normalization cap for time
    cap = (
        time_max
        if time_max is not None
        else torch.tensor(args.history + args.pred_window, device=args.device)
    )
    # 7) normalize the *1D* time vector
    combined_tt = utils.normalize_masked_tp(combined_tt_raw, att_min=0.0, att_max=cap)

    # 7.5) enforce strict monotonicity by adding a tiny per鈥恠tep jitter
    #     this shifts any dupes or zero鈥?negative鈥恉iffs by ~eps*cap
    eps = torch.finfo(combined_tt.dtype).eps * cap
    idxs = torch.arange(combined_tt.size(0), device=combined_tt.device)
    combined_tt = combined_tt + idxs * eps

    # 8) split back into observed vs. prediction
    observed_tp = combined_tt[:n_obs]  # (n_obs,)
    predicted_tp = combined_tt[n_obs:]  # (T - n_obs,)
    observed_data = combined_vals[:, :n_obs, :]  # (B, n_obs, D)
    predicted_data = combined_vals[:, n_obs:, :]  # (B, T-n_obs, D)
    observed_mask = combined_mask[:, :n_obs, :]
    predicted_mask = combined_mask[:, n_obs:, :]

    return {
        "observed_data": observed_data,
        "observed_tp": observed_tp,
        "observed_mask": observed_mask,
        "data_to_predict": predicted_data,
        "tp_to_predict": predicted_tp,
        "mask_predicted_data": predicted_mask,
    }


#####################################################################################################
# Main Data Parsing Function
#####################################################################################################


def get_input_and_pred_len(data_obj):
    """
    Scans one full epoch of train/val/test data to find:
      - max_input_len  = largest observed_data.shape[1]
      - max_pred_len   = largest data_to_predict.shape[1]
    Returns (max_input_len, max_pred_len).
    """

    max_input_len = 0
    max_pred_len = 0

    # We'll iterate through exactly one epoch per split.
    splits = [
        ("train", data_obj["train_dataloader"]),
        ("val", data_obj["val_dataloader"]),
    ]
    # test_dataloader may be None or have its own count
    if data_obj.get("test_dataloader") is not None:
        splits.append(("test", data_obj["test_dataloader"]))

    for name, dataloader in splits:
        print(f"Scanning {name} split ({len(dataloader)} batches)...")
        for batch in dataloader:
            # observed_data: (B, T_obs, D)
            # data_to_predict: (B, T_pred, D)
            T_obs = batch["observed_data"].shape[1]
            T_pred = batch.get("train_data_to_predict", batch["data_to_predict"]).shape[1]

            if T_obs > max_input_len:
                max_input_len = T_obs
            if T_pred > max_pred_len:
                max_pred_len = T_pred

    return max_input_len, max_pred_len


def _expand_independent_channels_out(out: dict):
    observed = out.get("observed_data")
    if not isinstance(observed, torch.Tensor) or observed.ndim != 3:
        return out

    batch_size, _, n_dim = observed.shape
    sample_index = torch.arange(batch_size, device=observed.device).repeat_interleave(n_dim)

    def _split_channels_tensor(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 3:
            return t.permute(0, 2, 1).reshape(batch_size * n_dim, t.shape[1], 1)
        if t.ndim == 2 and t.shape[0] == batch_size:
            return t.repeat_interleave(n_dim, dim=0)
        return t

    keys_to_split = [
        "observed_data",
        "observed_mask",
        "origin_observed_mask",
        "data_to_predict",
        "mask_predicted_data",
        "origin_mask_predicted_data",
        "train_data_to_predict",
        "train_mask_predicted_data",
        "notes_embeddings",
        "tau",
    ]
    for key in keys_to_split:
        value = out.get(key)
        if isinstance(value, torch.Tensor):
            out[key] = _split_channels_tensor(value)

    for key in ("observed_tp", "tp_to_predict", "train_tp_to_predict"):
        value = out.get(key)
        if isinstance(value, torch.Tensor) and value.ndim == 2 and value.shape[0] == batch_size:
            out[key] = value.repeat_interleave(n_dim, dim=0)

    if "notes_text" in out and isinstance(out["notes_text"], list):
        expanded_notes = []
        for seq in out["notes_text"]:
            expanded_notes.extend([list(seq)] * n_dim)
        out["notes_text"] = expanded_notes

    keep_mask = torch.ones(batch_size * n_dim, dtype=torch.bool, device=observed.device)
    pred_mask = out.get("mask_predicted_data")
    if isinstance(pred_mask, torch.Tensor) and pred_mask.ndim == 3:
        keep_mask &= pred_mask.sum(dim=(1, 2)) > 0
    obs_mask = out.get("observed_mask")
    if isinstance(obs_mask, torch.Tensor) and obs_mask.ndim == 3:
        keep_mask &= obs_mask.sum(dim=(1, 2)) > 0

    if not bool(keep_mask.any().item()):
        return out

    for key, value in list(out.items()):
        if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == keep_mask.shape[0]:
            out[key] = value[keep_mask]
        elif key == "notes_text" and isinstance(value, list) and len(value) == keep_mask.shape[0]:
            out[key] = [seq for seq, keep in zip(value, keep_mask.detach().cpu().tolist()) if keep]

    out["channel_index"] = torch.arange(n_dim, device=observed.device).repeat(batch_size)[keep_mask]
    out["original_sample_index"] = sample_index[keep_mask]
    return out


def show_ds_summary(args):
    dataset_path = resolve_dataset_path(args.data_root, args.dataset)

    if args.dataset.lower() == "ushcn" and os.path.isfile(
        os.path.join(dataset_path, "processed", "ushcn.pt")
    ):
        records = torch.load(os.path.join(dataset_path, "processed", "ushcn.pt"), map_location="cpu")
        lengths = [len(tt) for _, tt, _, _ in records]
        all_times = np.concatenate([tt.numpy() for _, tt, _, _ in records])
        all_masks = np.concatenate([mask.numpy() for _, _, _, mask in records], axis=0)
        num_features = records[0][2].shape[-1]
        summary = {
            "num_entities": len(records),
            "num_features": num_features,
            "num_unique_timestamps": len(np.unique(np.round(all_times, 6))),
            "num_observations": int(all_masks.sum()),
            "Mean IOI": f"{round(np.mean(np.diff(np.sort(all_times))), 4)} units",
            "timespan": f"{round(float(all_times.min()), 4)}~{round(float(all_times.max()), 4)}",
            "avg_seq_len": round(float(np.mean(lengths)), 2),
            "num_text": 0,
        }
        table = PrettyTable(["Metric", "Value"])
        for metric, value in summary.items():
            table.add_row([metric, value])
        print(table)
        return

    if args.dataset.lower() in {"physionet", "physionet2012"} and os.path.isdir(
        os.path.join(dataset_path, "processed")
    ):
        suffix = str(getattr(args, "physionet_quantization", 0.0))
        pt_files = [
            os.path.join(dataset_path, "processed", f"set-a_{suffix}.pt"),
            os.path.join(dataset_path, "processed", f"set-b_{suffix}.pt"),
            os.path.join(dataset_path, "processed", f"set-c_{suffix}.pt"),
        ]
        if all(os.path.isfile(p) for p in pt_files):
            records = []
            for p in pt_files:
                records.extend(torch.load(p, map_location="cpu"))
            lengths = [len(tt) for _, tt, _, _ in records]
            all_times = np.concatenate([tt.numpy() for _, tt, _, _ in records])
            all_masks = np.concatenate([mask.numpy() for _, _, _, mask in records], axis=0)
            num_features = records[0][2].shape[-1]
            summary = {
                "num_entities": len(records),
                "num_features": num_features,
                "num_unique_timestamps": len(np.unique(np.round(all_times, 6))),
                "num_observations": int(all_masks.sum()),
                "Mean IOI": f"{round(np.mean(np.diff(np.sort(all_times))), 4)} hours",
                "timespan": f"{round(float(all_times.min()), 4)}~{round(float(all_times.max()), 4)} hours",
                "avg_seq_len": round(float(np.mean(lengths)), 2),
                "num_text": 0,
            }
            table = PrettyTable(["Metric", "Value"])
            for metric, value in summary.items():
                table.add_row([metric, value])
            print(table)
            return

    # 1) Gather all paths to raw time_series.csv files
    data_glob = os.path.join(dataset_path, "processed", "*", "time_series.csv")
    paths = glob.glob(data_glob)
    if not paths:
        flat_path = os.path.join(dataset_path, "time_series.csv")
        if os.path.isfile(flat_path):
            paths = [flat_path]
        else:
            direct_glob = os.path.join(dataset_path, "*", "time_series.csv")
            paths = glob.glob(direct_glob)
            if not paths:
                raise FileNotFoundError(
                    f"No time_series.csv found for dataset '{args.dataset}' under either "
                    f"'{data_glob}', '{flat_path}', or '{direct_glob}'."
                )

    # 2) num_entities & num_features (from the first file)
    num_entities = len(paths)
    first_df = pd.read_csv(paths[0], parse_dates=["date_time"])
    feature_cols = [c for c in first_df.columns if c not in ["date_time", "record_id"]]
    num_features = len(feature_cols)

    # Prepare accumulators
    total_obs = 0
    feat_counts = np.zeros(num_features, dtype=float)
    all_times = []
    all_dts = []
    all_text_times = []  # NEW: to compute text temporal entropy
    total_text = 0

    # 3) Loop files to accumulate
    for p in paths:
        df = pd.read_csv(p, parse_dates=["date_time"])
        # a) observations per feature
        mask = df[feature_cols].notna().to_numpy(dtype=int)
        total_obs += mask.sum()
        feat_counts += mask.sum(axis=0)
        # b) timestamps
        times = df["date_time"].sort_values().to_numpy()
        all_times.append(times)
        # c) inter-obs intervals
        dts = np.diff(times).astype("timedelta64[s]").astype(float)
        all_dts.append(dts)

        # d) text
        text_path = p.replace("time_series.csv", "text.csv")
        if os.path.isfile(text_path):
            tdf = pd.read_csv(text_path, parse_dates=["date_time"])
            text_cols = [c for c in tdf.columns if c not in ("date_time", "record_id")]
            if len(text_cols) == 1:
                total_text += tdf[text_cols[0]].notna().sum()
                all_text_times.append(tdf["date_time"].dropna().to_numpy())

    # 4) Consolidate arrays
    all_times = np.concatenate(all_times)
    all_dts = np.concatenate(all_dts)
    num_unique_timestamps = len(np.unique(all_times))

    # 5) Feature Observability Entropy
    p_feat = feat_counts / total_obs
    feat_obs_entropy = -(p_feat * np.log(p_feat + 1e-12)).sum()
    H_feat_max = math.log(num_features)
    feat_obs_entropy_norm = feat_obs_entropy / H_feat_max

    # 6) Temporal Observation Entropy (numeric)
    K = 10
    t_min = all_times.min().astype("datetime64[s]").astype(float)
    t_max = all_times.max().astype("datetime64[s]").astype(float)
    bins = np.linspace(t_min, t_max, K + 1)
    counts, _ = np.histogram(all_times.astype("datetime64[s]").astype(float), bins=bins)
    p_time = counts / counts.sum()
    temp_obs_entropy = -(p_time * np.log(p_time + 1e-12)).sum()
    H_temp_max = math.log(K)
    temp_obs_entropy_norm = temp_obs_entropy / H_temp_max

    # 7) Temporal Observation Entropy (text)
    if total_text > 0 and len(all_text_times) > 0:
        all_text_times = np.concatenate(all_text_times)
        t_text_min = all_text_times.min().astype("datetime64[s]").astype(float)
        t_text_max = all_text_times.max().astype("datetime64[s]").astype(float)
        bins_text = np.linspace(t_text_min, t_text_max, K + 1)
        counts_text, _ = np.histogram(
            all_text_times.astype("datetime64[s]").astype(float), bins=bins_text
        )
        p_text_time = counts_text / counts_text.sum()
        temp_text_entropy = -(p_text_time * np.log(p_text_time + 1e-12)).sum()
        temp_text_entropy_norm = temp_text_entropy / H_temp_max
    else:
        temp_text_entropy_norm = None

    # 8) Mean IOI
    SEC_PER_UNIT = {
        "seconds": 1,
        "minutes": 60,
        "hours": 3600,
        "days": 86400,
        "weeks": 604800,
    }
    sec_per_unit = SEC_PER_UNIT[args.time_unit]
    mean_ioi = (all_dts / sec_per_unit).mean()

    # 9) Timespan
    start_str = pd.to_datetime(t_min, unit="s").strftime("%Y-%m-%d %H:%M:%S")
    end_str = pd.to_datetime(t_max, unit="s").strftime("%Y-%m-%d %H:%M:%S")
    timespan = f"{start_str}~{end_str}"

    # 10) Pretty print
    summary = {
        "num_entities": num_entities,
        "num_features": num_features,
        "num_unique_timestamps": num_unique_timestamps,
        "num_observations": int(total_obs),
        "Feat observability entropy (norm)": round(feat_obs_entropy_norm, 4),
        "Temporal observation entropy (norm)": round(temp_obs_entropy_norm, 4),
        "Mean IOI": f"{round(mean_ioi, 4)} {args.time_unit}",
        "timespan": timespan,
        "num_text": int(total_text),
        "Text temporal entropy (norm)": (
            round(temp_text_entropy_norm, 4)
            if temp_text_entropy_norm is not None
            else "N/A"
        ),
    }

    table = PrettyTable(["Metric", "Value"])
    for metric, value in summary.items():
        table.add_row([metric, value])
    print(table)


def parse_datasets(args, show_summary=True):
    """
    Load and split time-series data either by instance or by sliding-window samples.

    Parameters
    ----------
    args : argparse.Namespace
        Must have attributes:
          - data_root, dataset, device,
          - history, pred_window, stride, batch_size
          - (if patch_ts=True) patch_size, npatch, patch_stride
          - model, split_method, enable_text
    show_summary : bool
        If True, prints a summary of the dataset.
    """
    dataset_path = resolve_dataset_path(args.data_root, args.dataset)
    print(f"Using dataset path: {dataset_path}")
    if getattr(args, "use_paired_imputed_history", False):
        print(
            "Using paired imputed history protocol with root: "
            f"{getattr(args, 'paired_imputed_data_root', None)}"
        )

    # load & chunk everything in one go
    ds = ChunkedTimeSeriesDataset(
        root=dataset_path,
        history=args.history,
        pred_window=args.pred_window,
        stride=args.stride,
        device=args.device,
        time_unit=args.time_unit,
        unit_scale=getattr(args, "unit_scale", None),
        normalize=True,  # always normalize
        enable_text=args.enable_text,
        use_text_embeddings=args.use_text_embeddings,
        llm_model_fusion=args.llm_model_fusion,
        llm_layers_fusion=args.llm_layers_fusion,
        max_length=args.max_length,
        args=args,
    )
    if show_summary:
        show_ds_summary(args)

    all_chunks = ds.chunks  # each is (chunk_id, tt, vals, mask, texts[, origin_mask])
    if not all_chunks:
        raise ValueError("No chunks available! Check history/pred_window/stride.")

    # infer input_dim
    first_vals = all_chunks[0][2]
    input_dim = first_vals.size(-1)
    if getattr(args, "train_channels_independently", False):
        input_dim = 1

    # split into train/val/test by index
    if args.split_method == "instance":
        # keep all chunks of each record together
        rec_ids = sorted({cid.rsplit("_chunk", 1)[0] for cid, *_ in all_chunks})
        train_recs, test_recs = train_test_split(
            rec_ids, train_size=0.8, random_state=42, shuffle=True
        )
        train_recs, val_recs = train_test_split(
            train_recs, train_size=0.75, random_state=42, shuffle=False
        )

        train_idx = [
            i
            for i, (cid, *_) in enumerate(all_chunks)
            if cid.rsplit("_chunk", 1)[0] in train_recs
        ]
        val_idx = [
            i
            for i, (cid, *_) in enumerate(all_chunks)
            if cid.rsplit("_chunk", 1)[0] in val_recs
        ]
        test_idx = [
            i
            for i, (cid, *_) in enumerate(all_chunks)
            if cid.rsplit("_chunk", 1)[0] in test_recs
        ]

    elif args.split_method == "sample":
        # split within each record by temporal order
        grouped = defaultdict(list)
        for i, (cid, *_) in enumerate(all_chunks):
            rec_id, idx_str = cid.rsplit("_chunk", 1)
            grouped[rec_id].append((int(idx_str), i))

        train_idx, val_idx, test_idx = [], [], []
        for rec_id, lst in grouped.items():
            lst.sort(key=lambda x: x[0])
            N = len(lst)
            t_end = int(N * 0.6)
            v_end = int(N * 0.8)
            train_idx += [i for _, i in lst[:t_end]]
            val_idx += [i for _, i in lst[t_end:v_end]]
            test_idx += [i for _, i in lst[v_end:]]
    elif args.split_method == "grafiti_fold":
        rec_ids = sorted({cid.rsplit("_chunk", 1)[0] for cid, *_ in all_chunks})
        dataset_key = args.dataset.lower()
        fold = int(getattr(args, "grafiti_fold", 0))

        if dataset_key == "ushcn":
            rng = np.random.RandomState(432)
            folds = []
            rec_array = np.array(rec_ids)
            for _ in range(5):
                perm = rng.permutation(rec_array)
                test_size = max(1, int(round(len(rec_array) * 0.1)))
                test_recs = perm[:test_size]
                train_pool = perm[test_size:]
                val_size = max(1, int(round(len(train_pool) * 0.2)))
                val_recs = train_pool[:val_size]
                train_recs = train_pool[val_size:]
                folds.append((set(train_recs.tolist()), set(val_recs.tolist()), set(test_recs.tolist())))
        elif dataset_key in {"physionet", "physionet2012"}:
            rec_array = np.array(rec_ids)
            folds = []
            for _ in range(5):
                train_pool, test_recs = train_test_split(
                    rec_array, test_size=0.15, random_state=0, shuffle=True
                )
                train_recs, val_recs = train_test_split(
                    train_pool, test_size=0.2, random_state=0, shuffle=True
                )
                folds.append((set(train_recs.tolist()), set(val_recs.tolist()), set(test_recs.tolist())))
        else:
            raise ValueError(f"grafiti_fold split is only supported for USHCN/PhysioNet, got {args.dataset}")

        train_recs, val_recs, test_recs = folds[fold % len(folds)]
        train_idx = [
            i for i, (cid, *_) in enumerate(all_chunks) if cid.rsplit("_chunk", 1)[0] in train_recs
        ]
        val_idx = [
            i for i, (cid, *_) in enumerate(all_chunks) if cid.rsplit("_chunk", 1)[0] in val_recs
        ]
        test_idx = [
            i for i, (cid, *_) in enumerate(all_chunks) if cid.rsplit("_chunk", 1)[0] in test_recs
        ]
    else:
        raise ValueError(f"Unknown split_method: {args.split_method!r}")

    print(
        f"After chunking & splitting ({args.split_method}): "
        f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
    )

    # choose collate fn and defaults for patching
    if args.model == "tPatchGNN":
        collate_fn_to_use = patch_variable_time_collate_fn
        args.patch_size = args.patch_size or args.history // 5
        args.npatch = args.npatch or 5
        args.patch_stride = args.patch_stride or args.patch_size
        print(
            f"Using Patch Collate Fn: patch_size={args.patch_size}, "
            f"npatch={args.npatch}, patch_stride={args.patch_stride}"
        )
    elif args.model == "CRU":
        collate_fn_to_use = variable_time_collate_fn_CRU
        print("Using CRU Specific Collate Fn")
    elif args.model == "LatentODE":
        collate_fn_to_use = variable_time_collate_fn_ODE
        print("Using ODE Specific Collate Fn")
    else:
        collate_fn_to_use = variable_time_collate_fn
        print("Using Standard Collate Fn")

    tm = torch.tensor(
        args.history + args.pred_window, dtype=torch.float32, device=args.device
    )

    # multimodal collate wrapper, now padding tau to a Tensor
    def make_multimodal_collate_fn(base_collate, args, time_max):
        """
        Wraps an existing collate function to add either raw text or precomputed embeddings.

        Returns:
        - always adds 'tau': Tensor[B, N_max]
        - if args.enable_text and not args.use_text_embeddings:
            adds 'notes_text': List[List[str]]
        - if args.enable_text and args.use_text_embeddings:
            adds 'notes_embeddings': Tensor[B, N_max, d_txt]
        """
        from torch.nn.utils.rnn import pad_sequence

        def multimodal_collate(batch):
            # 1) get the base numeric batch
            numeric_batch = []
            for item in batch:
                if len(item) > 8:
                    numeric_batch.append(
                        (item[0], item[1], item[2], item[3], item[5], item[6], item[7], item[8])
                    )
                elif len(item) > 5:
                    numeric_batch.append((item[0], item[1], item[2], item[3], item[5]))
                else:
                    numeric_batch.append(item[:4])
            out = base_collate(numeric_batch, args, time_max)

            # 2) extract the fifth element: List[List[(t, payload)]]
            raws = [item[4] for item in batch]

            # 3) build tau (times) for every sample
            time_seqs = [
                torch.tensor(
                    [t for (t, _) in seq], dtype=torch.float32, device=args.device
                )
                for seq in raws
            ]
            tau = pad_sequence(time_seqs, batch_first=True, padding_value=0.0)
            out["tau"] = tau

            # 4) raw鈥恡ext branch
            if args.enable_text and not args.use_text_embeddings:
                out["notes_text"] = [[txt for (_, txt) in seq] for seq in raws]

            # 5) embeddings branch
            if args.enable_text and args.use_text_embeddings:
                # find d_txt from any non-empty seq
                d_txt = None
                for seq in raws:
                    if seq:
                        d_txt = seq[0][1].size(-1)
                        break
                if d_txt is None:
                    # No embeddings in this batch. Keep the text dimension so
                    # downstream fusion can return M_txt=False without a shape
                    # mismatch.
                    d_txt = int(getattr(args, "d_txt", 0) or 0)
                    emb_padded = torch.zeros((len(batch), 0, d_txt), device=args.device)
                else:
                    emb_seqs = []
                    for seq in raws:
                        if seq:
                            emb_seqs.append(torch.stack([e for (_, e) in seq], dim=0))
                        else:
                            emb_seqs.append(torch.zeros((0, d_txt), device=args.device))
                    emb_padded = pad_sequence(
                        emb_seqs, batch_first=True, padding_value=0.0
                    )
                out["notes_embeddings"] = emb_padded

            if getattr(args, "train_channels_independently", False):
                out = _expand_independent_channels_out(out)

            return out

        return multimodal_collate

    collate_fn = make_multimodal_collate_fn(collate_fn_to_use, args, tm)

    # build DataLoaders via Subset
    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)
    test_ds = Subset(ds, test_idx) if test_idx else None

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
    )
    test_loader = (
        DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
        )
        if test_ds
        else None
    )

    return {
        "train_dataloader": train_loader,
        "val_dataloader": val_loader,
        "test_dataloader": test_loader,
        "input_dim": input_dim,
        "time_max": tm,
        "ds": ds,
    }


