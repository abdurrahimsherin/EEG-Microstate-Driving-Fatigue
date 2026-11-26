from __future__ import annotations
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_ROOT = Path(r"D:\EEG_RT_Behavior\Statistical_Features_Selected_19_OffsetCorrected")
OUTPUT_ROOT = Path(r"D:\EEG_RT_Behavior\Statistical_Features_Selected_19_OffsetCorrected_Normalized")
EXPECTED_SUBJECTS = 19
EXPECTED_ALERT = 1592
EXPECTED_FATIGUE = 1066
N_SAMPLES = 500

META = ["subject", "recording", "event_id", "condition", "Target"]
FEATURES = [
    "Mean_Absolute_Amplitude_uV",
    "Energy_Demeaned_uV2",
    "Variance_uV2",
    "RMS_Demeaned_uV",
    "Zero_Crossing_Rate_Demeaned",
]
NORMALIZED = [
    "Mean_Absolute_Amplitude_Norm",
    "Energy_Demeaned_Norm",
    "Variance_Norm",
    "RMS_Demeaned_Norm",
    "Zero_Crossing_Rate_Demeaned_Norm",
]
SCALES = {
    "Mean_Absolute_Amplitude_uV": 5.0,
    "Energy_Demeaned_uV2": 25000.0,
    "Variance_uV2": 50.0,
    "RMS_Demeaned_uV": 7.0,
    "Zero_Crossing_Rate_Demeaned": 0.075,
}
AUDIT_COLUMNS = [
    "subject", "recording", "event_id", "condition", "source_file",
    "feature", "original_value", "filled_value", "action",
]


def subject_id(recording: str) -> str:
    match = re.match(r"(?i)^s(\d+)_", recording)
    if not match:
        raise ValueError(f"Invalid recording identifier: {recording!r}")
    return f"S{int(match.group(1)):02d}"


def read_and_validate(path: Path, condition: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    missing_columns = set(META + FEATURES) - set(df.columns)
    if missing_columns:
        raise ValueError(f"{path.name}: missing columns {sorted(missing_columns)}")
    if df.empty or df[META].isna().any().any():
        raise ValueError(f"{path.name}: empty rows or missing subject/event/label fields")
    df = df[META + FEATURES].copy()
    if not df["condition"].astype(str).eq(condition).all():
        raise ValueError(f"{path.name}: condition does not match its input folder")
    expected_target = 0 if condition == "Alert" else 1
    targets = pd.to_numeric(df["Target"], errors="coerce")
    if not targets.eq(expected_target).all():
        raise ValueError(f"{path.name}: Target labels disagree with {condition}")
    df["Target"] = targets.astype(int)
    if df["subject"].nunique() != 1 or df["recording"].nunique() != 1:
        raise ValueError(f"{path.name}: each CSV must contain only one recording")
    recording = str(df["recording"].iat[0])
    if not df["subject"].astype(str).eq(subject_id(recording)).all():
        raise ValueError(f"{path.name}: subject disagrees with recording ID")
    events = pd.to_numeric(df["event_id"], errors="coerce")
    if events.isna().any() or not np.isfinite(events).all() or not (events == np.floor(events)).all():
        raise ValueError(f"{path.name}: event_id contains a missing, fractional or invalid value")
    df["event_id"] = events.astype("int64")
    if df["event_id"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate event_id")
    for col in FEATURES:
        original = df[col]
        numeric = pd.to_numeric(original, errors="coerce")
        bad_text = original.notna() & numeric.isna()
        if bad_text.any():
            raise ValueError(f"{path.name}: unexpected nonnumeric text in {col}: "
                             f"{original[bad_text].head(3).tolist()}")
        vals = numeric.to_numpy(dtype="float64")
        if np.isinf(vals).any():
            raise ValueError(f"{path.name}: infinity in {col} is corrupted data, not a missing value")
        if (vals[np.isfinite(vals)] < 0).any():
            raise ValueError(f"{path.name}: negative values in {col}")
        df[col] = vals
    zcr = df["Zero_Crossing_Rate_Demeaned"].to_numpy(dtype="float64")
    if np.any(zcr[np.isfinite(zcr)] > 1.0 + 1e-12):
        raise ValueError(f"{path.name}: ZCR above 1")
    return df


def audit_row(df: pd.DataFrame, index: int, feature: str, file: Path,
              action: str, filled_value: float) -> dict:
    row = df.iloc[index]
    return dict(subject=str(row["subject"]), recording=str(row["recording"]),
                event_id=int(row["event_id"]), condition=str(row["condition"]),
                source_file=file.name, feature=feature,
                original_value=str(row[feature]), filled_value=float(filled_value),
                action=action)


def normalize_one(df: pd.DataFrame, file: Path, policy: str):

    values = {feature: df[feature].to_numpy(dtype="float64", copy=True)
              for feature in FEATURES}
    logs = []
    stats = Counter()


    en = values["Energy_Demeaned_uV2"]
    var = values["Variance_uV2"]
    en_missing = np.isnan(en)
    var_missing = np.isnan(var)
    en_from_var = en_missing & np.isfinite(var)
    var_from_en = var_missing & np.isfinite(en)
    for idx in np.flatnonzero(en_from_var):
        en[idx] = N_SAMPLES * var[idx]
        logs.append(audit_row(df, idx, "Energy_Demeaned_uV2", file,
                              "reconstructed_exactly_from_variance", en[idx]))
    for idx in np.flatnonzero(var_from_en):
        var[idx] = en[idx] / N_SAMPLES
        logs.append(audit_row(df, idx, "Variance_uV2", file,
                              "reconstructed_exactly_from_energy", var[idx]))
    stats["algebraically_reconstructed_values"] += int(en_from_var.sum() + var_from_en.sum())

    both_valid = np.isfinite(en) & np.isfinite(var)
    if not np.allclose(en[both_valid], N_SAMPLES * var[both_valid],
                       rtol=2e-6, atol=1e-4):
        idx = int(np.flatnonzero(both_valid & ~np.isclose(
            en, N_SAMPLES * var, rtol=2e-6, atol=1e-4, equal_nan=True))[0])
        raise ValueError(f"{file.name}, event {df['event_id'].iat[idx]}: "
                         "Energy != 500 * Variance; check input data")


    both_absent = np.flatnonzero(np.isnan(en) & np.isnan(var))
    if len(both_absent) and policy == "fixed":
        mae_observed = values["Mean_Absolute_Amplitude_uV"]
        rms_observed = values["RMS_Demeaned_uV"]
        for idx in both_absent:
            required_v = SCALES["Variance_uV2"]
            if np.isfinite(rms_observed[idx]):
                required_v = max(required_v, float(rms_observed[idx]) ** 2)
            if np.isfinite(mae_observed[idx]):
                required_v = max(required_v, float(mae_observed[idx]) ** 2)
            vfill = required_v * (1 + 1e-9)
            var[idx] = vfill
            en[idx] = N_SAMPLES * vfill
            for feature, fill in (("Variance_uV2", vfill),
                                  ("Energy_Demeaned_uV2", en[idx])):
                logs.append(audit_row(df, int(idx), feature, file,
                                      "paired_consistent_reference_imputation", fill))
            stats["fixed_imputed_values"] += 2

    for col in FEATURES:
        missing = np.flatnonzero(np.isnan(values[col]))
        if not len(missing):
            continue
        if policy == "error":
            raise ValueError(f"{file.name}: {len(missing)} missing values in {col}; "
                             f"first event_id={int(df['event_id'].iat[int(missing[0])])}. "
                             "Use --missing-policy fixed to explicitly fill and audit.")
        for idx in missing:
            fill = float(SCALES[col])
            if col == "RMS_Demeaned_uV":

                upper = float(np.sqrt(values["Variance_uV2"][idx]))
                mae_known = values["Mean_Absolute_Amplitude_uV"][idx]
                lower = float(mae_known) if np.isfinite(mae_known) else 0.0
                fill = min(upper, max(fill, lower))
            elif col == "Mean_Absolute_Amplitude_uV":

                rms_known = values["RMS_Demeaned_uV"][idx]
                if np.isfinite(rms_known):
                    fill = min(fill, float(rms_known))
            values[col][idx] = fill
            logs.append(audit_row(df, int(idx), col, file,
                                  "reference_imputation_with_physical_constraints", fill))
        stats["fixed_imputed_values"] += int(len(missing))


    if not np.allclose(values["Energy_Demeaned_uV2"],
                       N_SAMPLES * values["Variance_uV2"], rtol=2e-6, atol=1e-4):
        raise ValueError(f"{file.name}: Energy/Variance relationship failed after filling")


    mae = values["Mean_Absolute_Amplitude_uV"]
    rms = values["RMS_Demeaned_uV"]
    v = values["Variance_uV2"]
    if np.any(mae > rms + 1e-5) or np.any(rms ** 2 > v + 1e-3):


        raise ValueError(f"{file.name}: MAE/RMS/Variance mathematical relationship "
                         "failed (possibly because of missing values). Review the audit.")

    output = df[META].copy()
    for source_col, output_col in zip(FEATURES, NORMALIZED):
        arr = values[source_col]
        scale = SCALES[source_col]
        mapped = arr / (arr + scale)
        if not np.isfinite(mapped).all() or np.any((mapped < 0) | (mapped >= 1)):
            raise ValueError(f"{file.name}: invalid normalized range in {output_col}")
        output[output_col] = mapped
    if not output[META].equals(df[META]):
        raise AssertionError(f"{file.name}: source metadata changed")
    return output, logs, stats


def run(input_root: Path, output_root: Path, missing_policy: str,
        validate_only: bool = False):
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_root}")
    if (input_root == output_root or output_root.is_relative_to(input_root)
            or input_root.is_relative_to(output_root)):
        raise ValueError("Output folder must be separate from the original input tree")
    if not validate_only and output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output_root}. "
                              "Use a fresh --output-root; originals will not be overwritten.")

    print("Input:", input_root)
    print("New output:", output_root)
    print("Normalization: x / (x + fixed feature-specific constant)")
    print("Missing policy:", missing_policy)
    frames = []
    to_save = []
    all_audits = []
    all_stats = Counter()
    pairings = {"Alert": set(), "Fatigue": set()}
    observed_counts = Counter()
    source_keys = set()

    for condition in ("Alert", "Fatigue"):
        folder = input_root / condition
        if not folder.is_dir():
            raise FileNotFoundError(f"Required condition folder missing: {folder}")
        files = sorted(folder.glob("*.csv"))
        if len(files) != EXPECTED_SUBJECTS:
            raise ValueError(f"{folder}: expected 19 subject CSV files, found {len(files)}")
        for index, file in enumerate(files, 1):
            raw = read_and_validate(file, condition)
            normalized, audits, counters = normalize_one(raw, file, missing_policy)
            subj = str(raw["subject"].iat[0]); rec = str(raw["recording"].iat[0])
            if subj in pairings[condition]:
                raise ValueError(f"Duplicate {condition} subject: {subj}")
            pairings[condition].add(subj)
            observed_counts[condition] += len(raw)
            for event in raw["event_id"]:
                key = (rec, int(event))
                if key in source_keys:
                    raise ValueError(f"Duplicate event identity across files: {key}")
                source_keys.add(key)
            all_audits.extend(audits)
            all_stats.update(counters)
            frames.append(normalized)
            to_save.append((output_root / condition / file.name, normalized))
            print(f"[{index:02d}/{len(files)}] {condition:7s} | {subj} | "
                  f"epochs={len(raw):3d} | missing handled={len(audits)}", flush=True)

    if pairings["Alert"] != pairings["Fatigue"] or len(pairings["Alert"]) != EXPECTED_SUBJECTS:
        raise ValueError("Alert and Fatigue files do not contain the same 19 subjects")
    if (observed_counts["Alert"], observed_counts["Fatigue"]) != (EXPECTED_ALERT, EXPECTED_FATIGUE):
        raise ValueError(f"Expected Alert={EXPECTED_ALERT}, Fatigue={EXPECTED_FATIGUE}, "
                         f"found {dict(observed_counts)}")

    combined = pd.concat(frames, ignore_index=True).sort_values(
        ["recording", "event_id"], kind="stable").reset_index(drop=True)
    if len(combined) != EXPECTED_ALERT + EXPECTED_FATIGUE:
        raise ValueError("Combined event count mismatch")
    if combined[NORMALIZED].isna().any().any():
        raise ValueError("Unexpected missing normalized values")

    if validate_only:
        print("\nVALIDATION PASSED. 19 subjects; 2,658 epochs; no output files written.")
        print("Missing values handled:", dict(all_stats), "total audit entries:", len(all_audits))
        return combined


    (output_root / "Alert").mkdir(parents=True, exist_ok=True)
    (output_root / "Fatigue").mkdir(parents=True, exist_ok=True)
    for path, table in to_save:
        table.to_csv(path, index=False, float_format="%.12g")
    combined.to_csv(output_root / "ALL_SELECTED19_STATISTICAL_NORMALIZED.csv",
                    index=False, float_format="%.12g")
    pd.DataFrame(all_audits, columns=AUDIT_COLUMNS).to_csv(
        output_root / "MISSING_STATISTICAL_VALUES_AUDIT.csv", index=False)
    report = {
        "source_root": str(input_root), "new_output_root": str(output_root),
        "subjects": EXPECTED_SUBJECTS,
        "total_epochs": len(combined), "Alert_epochs": observed_counts["Alert"],
        "Fatigue_epochs": observed_counts["Fatigue"],
        "source_columns": FEATURES, "normalized_columns": NORMALIZED,
        "fixed_scaling_constants": SCALES,
        "formula": "y=x/(x+s), where s is a documented fixed positive constant",
        "method": "fit-free, label-free, per-feature monotonic transform",
        "missing_policy": missing_policy,
        "algebraically_reconstructed_values": all_stats["algebraically_reconstructed_values"],
        "fixed_imputed_values": all_stats["fixed_imputed_values"],
        "missing_audit_entries": len(all_audits),
        "energy_variance_warning": "Energy == 500 * Variance exactly (fixed-length demeaned epochs); these are redundant",
        "future_LOSO_note": "If fitting scalers or imputers, fit them within each training fold only. Inspect any imputation audit before scientific analysis.",
        "no_relabeling_or_epoch_changes": True,
        "source_files_preserved": True,
    }
    (output_root / "STATISTICAL_NORMALIZATION_METHODS.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("\n============== NORMALIZATION COMPLETED ==============")
    print(f"Subjects: 19 | Alert: 1,592 | Fatigue: 1,066 | Total: {len(combined):,}")
    print(f"Separate normalized CSVs: {len(to_save)} (19 Alert + 19 Fatigue)")
    print(f"Algebraically reconstructed: {all_stats['algebraically_reconstructed_values']}")
    print(f"Fixed-value imputations:    {all_stats['fixed_imputed_values']}")
    print("Saved to:", output_root)
    print("Original EEG and statistical feature files were not changed.")
    return combined


def self_test():
    df = pd.DataFrame({
        "subject": ["S01"], "recording": ["s01_test"], "event_id": [3],
        "condition": ["Alert"], "Target": [0],
        "Mean_Absolute_Amplitude_uV": [4.0],
        "Energy_Demeaned_uV2": [50000.0], "Variance_uV2": [100.0],
        "RMS_Demeaned_uV": [9.0],
        "Zero_Crossing_Rate_Demeaned": [0.075],
    })
    a, logs, stats = normalize_one(df, Path("S01.csv"), "fixed")
    assert not logs
    for input_col, output_col in zip(FEATURES, NORMALIZED):
        raw = float(df[input_col].iat[0]); s = SCALES[input_col]
        assert np.isclose(float(a[output_col].iat[0]), raw / (raw + s))
    assert a["Target"].iat[0] == 0 and a["event_id"].iat[0] == 3

    b = df.copy(); b.loc[0, "Energy_Demeaned_uV2"] = np.nan
    _, audit, _ = normalize_one(b, Path("S01.csv"), "fixed")
    assert any(x["action"] == "reconstructed_exactly_from_variance" for x in audit)

    c = df.copy(); c.loc[0, "Zero_Crossing_Rate_Demeaned"] = np.nan
    out, audit, _ = normalize_one(c, Path("S01.csv"), "fixed")
    assert len(audit) == 1 and np.isclose(out[NORMALIZED[-1]].iat[0], 0.5)
    try:
        normalize_one(c, Path("S01.csv"), "error")
    except ValueError:
        pass
    else:
        raise AssertionError("Missing value not rejected by 'error' policy")
    d = df.copy(); d.loc[0, "Energy_Demeaned_uV2"] = 20000.0
    try:
        normalize_one(d, Path("S01.csv"), "fixed")
    except ValueError:
        pass
    else:
        raise AssertionError("Inconsistent energy/variance accepted")
    e = df.copy(); e.loc[0, "Energy_Demeaned_uV2"] = np.nan
    e.loc[0, "Variance_uV2"] = np.nan
    _, e_audit, _ = normalize_one(e, Path("S01.csv"), "fixed")
    assert len(e_audit) == 2
    f = df.copy(); f.loc[0, "RMS_Demeaned_uV"] = np.nan
    f.loc[0, "Variance_uV2"] = 16.0
    f.loc[0, "Energy_Demeaned_uV2"] = 8000.0

    _, f_audit, _ = normalize_one(f, Path("S01.csv"), "fixed")
    assert len(f_audit) == 1
    print("SELF-TEST PASSED: scaling, metadata, missing recovery, audited fill, strict validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--missing-policy", choices=("fixed", "error"), default="fixed")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args.input_root, args.output_root, args.missing_policy, args.validate_only)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nERROR:", e, file=sys.stderr)
        raise
