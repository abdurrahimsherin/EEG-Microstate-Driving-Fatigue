from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

EEG_ROOT = Path(r"D:\EEG_RT_Behavior\Preprocessed_Selected_19_Files")
ORIGINAL_OUTPUT = Path(r"D:\EEG_RT_Behavior\Cao2019_ALL_62_SADNet_RT_MAX10SEC_OUTPUT")
ENTROPY_REFERENCE = Path(r"D:\EEG_RT_Behavior\Entropy_Features_Selected_19")
PSD_OUTPUT = Path(r"D:\EEG_RT_Behavior\PSD_Features_Selected_19")

FS = 250.0
N_SAMPLES = 500
N_CHANNELS = 30
WELCH_NPERSEG = 250
WELCH_NOVERLAP = 125
EXPECTED_SUBJECTS = 19
EXPECTED_ALERT = 1592
EXPECTED_FATIGUE = 1066
PTP_LIMIT_UV = 150.0
BANDS = {"Theta": (4.0, 8.0), "Alpha": (8.0, 13.0), "Beta": (13.0, 30.0)}
PSD_COLS = [
    "Theta_Power_uV2", "Alpha_Power_uV2", "Beta_Power_uV2",
    "Theta_Beta_Ratio", "Theta_Alpha_Beta_Ratio",
]
META_COLS = ["subject", "recording", "event_id", "condition", "Target"]
REQUIRED_AUDIT = [
    "subject", "recording", "event_id", "condition", "paper_label", "rt_valid",
    "local_rt_sec", "global_rt_sec", "alert_threshold_sec", "fatigue_threshold_sec",
    "rt_status", "eeg_selected", "eeg_exclusion_reason", "deviation_code",
    "deviation_sample", "epoch_start_sample", "epoch_stop_sample_exclusive",
]


def subject_id(recording: str) -> str:
    match = re.match(r"(?i)^s(\d+)(?:_|$)", recording)
    if not match:
        raise ValueError(f"Unrecognized recording ID {recording!r}")
    return f"S{int(match.group(1)):02d}"


def bool_series(s: pd.Series) -> pd.Series:
    z = s.astype(str).str.strip().str.lower()
    if not z.isin(["true", "false", "1", "0", "1.0", "0.0"]).all():
        raise ValueError(f"Unexpected values in boolean field: {s.unique()[:8]}")
    return z.isin(["true", "1", "1.0"])


def psd_for_epoch(eeg_volts: np.ndarray) -> list[float]:
    x = np.asarray(eeg_volts, dtype=np.float64)
    if x.shape != (N_CHANNELS, N_SAMPLES):
        raise ValueError(f"EEG epoch must have shape (30,500); got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite EEG samples; cannot compute PSD")
    eeg_uv = x * 1e6
    if np.any(np.std(eeg_uv, axis=1, ddof=0) < 1e-10):
        raise ValueError("Constant/nearly constant EEG channel; do not silently impute")

    frequencies, psd = welch(
        eeg_uv, fs=FS, window="hann", nperseg=WELCH_NPERSEG,
        noverlap=WELCH_NOVERLAP, detrend="constant", scaling="density",
        average="mean", axis=-1, return_onesided=True,
    )
    if psd.shape[0] != N_CHANNELS or np.any(~np.isfinite(psd)) or np.any(psd < 0):
        raise ValueError("Invalid Welch PSD")
    widths = np.diff(frequencies)
    if not np.allclose(widths, widths[0], atol=1e-12) or widths[0] <= 0:
        raise ValueError("Expected evenly spaced Welch frequency bins")
    df = float(widths[0])
    if not np.isclose(df, 1.0, atol=1e-12):
        raise ValueError(f"Expected 1-Hz Welch PSD bins, got {df}")
    band_means = []
    for name, (low, high) in BANDS.items():
        mask = (frequencies >= low) & (frequencies < high)
        if not mask.any():
            raise ValueError(f"No spectral bins in band {name}")
        bandpower_per_channel = np.sum(psd[:, mask], axis=1) * df
        band_means.append(float(bandpower_per_channel.mean()))

    theta, alpha, beta = band_means
    if not np.all(np.isfinite(band_means)) or np.any(np.array(band_means) < 0):
        raise ValueError(f"Invalid linear band power: {band_means}")
    if beta <= 0.0:
        raise ValueError("Beta power is zero; cannot define band-power ratios")
    features = [theta, alpha, beta, theta / beta, (theta + alpha) / beta]
    if not np.isfinite(features).all():
        raise ValueError("Non-finite PSD feature(s)")
    return features


def validate_rt_label(row: pd.Series) -> None:
    cond = str(row["condition"])
    if cond not in ("Alert", "Fatigue"):
        raise ValueError(f"Selected epoch has unexpected condition: {cond}")
    if str(row["rt_status"]) != "valid":
        raise ValueError("Accepted epoch has invalid RT status")
    rt = float(row["local_rt_sec"])
    grt = float(row["global_rt_sec"])
    at = float(row["alert_threshold_sec"])
    ft = float(row["fatigue_threshold_sec"])
    if not all(map(np.isfinite, [rt, grt, at, ft])) or not 0.05 <= rt <= 10.0:
        raise ValueError("Accepted event has invalid RT or thresholds")
    if cond == "Alert":
        valid = (int(row["paper_label"]) == 2 and rt < at and grt < at
                 and not np.isclose(rt, at, atol=1e-12, rtol=0.)
                 and not np.isclose(grt, at, atol=1e-12, rtol=0.))
    else:
        valid = (int(row["paper_label"]) == 1 and rt > ft and grt > ft
                 and not np.isclose(rt, ft, atol=1e-12, rtol=0.)
                 and not np.isclose(grt, ft, atol=1e-12, rtol=0.))
    if not valid:
        raise ValueError(f"Original RT labeling integrity mismatch: event={row['event_id']}")


def read_original_selected(original_dir: Path, recording: str) -> pd.DataFrame:
    filename = original_dir / "recordings" / recording / "ALL_EVENTS_RT_AND_EEG_SELECTION.csv"
    if not filename.is_file():
        raise FileNotFoundError(f"Required original RT-selection audit missing: {filename}")
    df = pd.read_csv(filename, low_memory=False)
    missing = set(REQUIRED_AUDIT).difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {filename}: {sorted(missing)}")
    if df["event_id"].isna().any() or df["event_id"].duplicated().any():
        raise ValueError(f"Invalid/duplicated event_id in {filename}")
    if not df["recording"].astype(str).eq(recording).all():
        raise ValueError(f"Wrong recording in {filename}")
    if not df["subject"].astype(str).str.upper().eq(subject_id(recording)).all():
        raise ValueError(f"Wrong subject in {filename}")
    chosen = df.loc[bool_series(df["eeg_selected"])].copy()
    if not bool_series(chosen["rt_valid"]).all():
        raise ValueError(f"Invalid RT selected for {recording}")
    if not chosen["eeg_exclusion_reason"].astype(str).eq("accepted").all():
        raise ValueError(f"Nonaccepted EEG selected in {recording}")
    for _, row in chosen.iterrows():
        validate_rt_label(row)
        code = int(row["deviation_code"])
        start = int(row["epoch_start_sample"])
        stop = int(row["epoch_stop_sample_exclusive"])
        if code not in (251, 252) or stop - start != N_SAMPLES or stop != int(row["deviation_sample"]):
            raise ValueError(f"Incorrect epoch/marker bounds: {recording}, event {row['event_id']}")
    return chosen.sort_values(["epoch_start_sample", "event_id"]).reset_index(drop=True)


def find_original_events(raw, selected: pd.DataFrame, recording: str) -> None:
    events = {}
    for ann in raw.annotations:
        desc = str(ann["description"]).strip()
        parsed = re.sub(
            r"^(?:Stimulus|Response|Event|Marker|Trigger)\s*[/_:\-]?\s*"
            r"(?:S|R)?\s*[/_:\-]?\s*", "", desc, flags=re.I,
        )
        if not re.fullmatch(r"0*25[1-4]", parsed):
            continue
        code = int(parsed)
        if code not in (251, 252):
            continue
        sec = float(ann["onset"]) - float(raw.first_time)
        idx = int(round(sec * FS))
        events.setdefault(idx, set()).add(code)
    for e in selected.itertuples(index=False):
        if int(e.deviation_code) not in events.get(int(e.deviation_sample), set()):
            raise ValueError(f"{recording}, event {e.event_id}: FIF annotation position disagrees with original audit")


def build_plan(eeg_root: Path, original_dir: Path) -> dict:
    folders = sorted(p for p in eeg_root.iterdir() if p.is_dir())
    if len(folders) != EXPECTED_SUBJECTS:
        raise RuntimeError(f"Expected 19 selected recording subfolders; found {len(folders)}: {eeg_root}")
    if len({subject_id(p.name) for p in folders}) != EXPECTED_SUBJECTS:
        raise RuntimeError("Recording folders do not represent 19 distinct subjects")
    plan = {}
    seen = set()
    counts = Counter()
    for i, folder in enumerate(folders, 1):
        rec = folder.name
        fif = folder / "cleaned_continuous_raw.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"Missing cleaned EEG FIF: {fif}")
        chosen = read_original_selected(original_dir, rec)
        for e in chosen.itertuples(index=False):
            key = (rec, int(e.event_id), str(e.condition))
            if key in seen:
                raise ValueError(f"Repeated event identity: {key}")
            seen.add(key)
            counts[str(e.condition)] += 1
        if not chosen.condition.eq("Alert").any() or not chosen.condition.eq("Fatigue").any():
            raise RuntimeError(f"One Alert/Fatigue condition absent for {rec}")
        print(f"[{i:02d}/{len(folders)}] {rec}: Alert={int(chosen.condition.eq('Alert').sum())}, "
              f"Fatigue={int(chosen.condition.eq('Fatigue').sum())}", flush=True)
        plan[rec] = (fif, chosen)
    if (counts["Alert"], counts["Fatigue"]) != (EXPECTED_ALERT, EXPECTED_FATIGUE):
        raise RuntimeError(f"RT-selected counts changed! Actual {dict(counts)}, expected "
                           f"Alert={EXPECTED_ALERT} / Fatigue={EXPECTED_FATIGUE}. STOP.")
    if len(seen) != EXPECTED_ALERT + EXPECTED_FATIGUE:
        raise RuntimeError("Original event identity count unexpectedly changed")
    print(f"\nEXACT-EPOCH MANIFEST VALIDATED: recordings=19; subjects=19; "
          f"Alert={counts['Alert']:,}, Fatigue={counts['Fatigue']:,}, "
          f"total={len(seen):,}", flush=True)
    return plan


def check_previous_entropy_identity(plan: dict, entropy_root: Path) -> dict:
    combined = entropy_root / "ALL_SELECTED19_ENTROPY_FEATURES.csv"
    manifest = entropy_root / "ORIGINAL_EVENT_AND_EPOCH_IDENTITY_AUDIT.csv"
    expected = {}
    for rec, (_, selected) in plan.items():
        for e in selected.itertuples(index=False):
            key = (rec, int(e.event_id))
            expected[key] = (str(e.condition), 0 if e.condition == "Alert" else 1,
                             int(e.epoch_start_sample), int(e.epoch_stop_sample_exclusive))
    status = {}
    for filename, require_bounds in [(combined, False), (manifest, True)]:
        label = filename.name
        if not filename.is_file():
            print(f"INFO: Optional previous entropy reference absent: {filename}", flush=True)
            status[label] = "not_present; original RT audit remains authoritative"
            continue
        tab = pd.read_csv(filename, low_memory=False)
        basic = {"recording", "event_id", "condition"}
        if not basic.issubset(tab.columns):
            raise ValueError(f"Cannot compare previous entropy file {filename}: missing {basic-set(tab.columns)}")
        target_col = "Target" if "Target" in tab.columns else "target"
        if target_col not in tab.columns:
            raise ValueError(f"Previous entropy file missing Target/target: {filename}")
        if require_bounds and not {"epoch_start_sample", "epoch_stop_sample_exclusive"}.issubset(tab.columns):
            raise ValueError(f"Previous entropy identity audit missing sample bounds: {filename}")
        seen = set()
        for e in tab.itertuples(index=False):
            key = (str(e.recording), int(e.event_id))
            if key in seen or key not in expected:
                raise ValueError(f"Duplicate/unexpected previous entropy event in {filename}: {key}")
            seen.add(key)
            cls, target, start, stop = expected[key]
            old_target = int(getattr(e, target_col))
            if str(e.condition) != cls or old_target != target:
                raise ValueError(f"PSD-vs-entropy condition/target mismatch: {filename}, {key}")
            if require_bounds and (int(e.epoch_start_sample) != start or
                                   int(e.epoch_stop_sample_exclusive) != stop):
                raise ValueError(f"PSD-vs-entropy exact sample mismatch: {filename}, {key}")
        if seen != set(expected):
            raise ValueError(f"PSD-vs-entropy event set mismatch in {filename}: "
                             f"missing={len(set(expected)-seen)}")
        status[label] = f"PASS: {len(seen)} exact selected event identities"
        print(f"CHECKED previous entropy reference: {label}: {len(seen)} matching events", flush=True)
    return status


def validate_raw_and_annotations(raw, selected: pd.DataFrame, recording: str) -> None:
    if not np.isclose(float(raw.info["sfreq"]), FS, atol=1e-6):
        raise ValueError(f"{recording}: 250-Hz sampling rate expected")
    if len(raw.ch_names) != N_CHANNELS or any(c != "eeg" for c in raw.get_channel_types()):
        raise ValueError(f"{recording}: expected exactly 30 EEG channels")
    if raw.info["bads"]:
        raise ValueError(f"{recording}: bad channels not resolved: {raw.info['bads']}")
    if (selected["epoch_start_sample"].astype(int) < 0).any() or (selected["epoch_stop_sample_exclusive"].astype(int) > raw.n_times).any():
        raise ValueError(f"{recording}: original epoch out of bounds for current FIF")
    find_original_events(raw, selected, recording)


def extract(plan: dict, output_dir: Path, validate_only: bool, identity_check: dict) -> None:
    if not validate_only and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output already contains files: {output_dir}. "
                              "Use --output with a NEW empty directory; do not overwrite earlier results.")
    frames = []
    audit_rows = []
    print("\nVerifying FIFs, event positions, and RT labels...", flush=True)
    for i, (rec, (filename, selected)) in enumerate(sorted(plan.items()), 1):
        raw = mne.io.read_raw_fif(str(filename), preload=False, verbose="ERROR")
        validate_raw_and_annotations(raw, selected, rec)
        if validate_only:
            print(f"  [{i:02d}/{len(plan)}] {rec}: verified {len(selected)} events", flush=True)
            continue
        rows = []
        for j, e in enumerate(selected.itertuples(index=False), 1):
            start = int(e.epoch_start_sample)
            stop = int(e.epoch_stop_sample_exclusive)
            eeg_volts = raw.get_data(start=start, stop=stop, picks="eeg")
            if eeg_volts.shape != (N_CHANNELS, N_SAMPLES) or not np.isfinite(eeg_volts).all():
                raise ValueError(f"{rec}, event={e.event_id}: original 30×500 EEG epoch unavailable")
            ptp_uv = float(np.max(np.ptp(eeg_volts, axis=1)) * 1e6)
            if ptp_uv > PTP_LIMIT_UV + 1e-8:
                raise ValueError(f"{rec}, event={e.event_id}: original 150-µV peak-to-peak QC disagrees")
            try:
                values = psd_for_epoch(eeg_volts)
            except ValueError as exc:
                raise ValueError(f"{rec}, event={e.event_id}, condition={e.condition}: {exc}") from exc
            label = 0 if e.condition == "Alert" else 1
            row = dict(subject=subject_id(rec), recording=rec, event_id=int(e.event_id),
                       condition=str(e.condition), Target=label)
            row.update(dict(zip(PSD_COLS, values)))
            rows.append(row)
            audit_rows.append(dict(subject=subject_id(rec), recording=rec, event_id=int(e.event_id),
                                   condition=str(e.condition), Target=label,
                                   deviation_code=int(e.deviation_code), deviation_sample=int(e.deviation_sample),
                                   epoch_start_sample=start, epoch_stop_sample_exclusive=stop,
                                   local_rt_sec=float(e.local_rt_sec), global_rt_sec=float(e.global_rt_sec),
                                   max_channel_ptp_uv=ptp_uv))
            if j % 25 == 0 or j == len(selected):
                print(f"  [{i:02d}/{len(plan)}] {rec}: {j}/{len(selected)} PSD epochs", flush=True)
        frames.append(pd.DataFrame(rows, columns=META_COLS + PSD_COLS))
    if validate_only:
        print("\nVALIDATION PASSED: RT/EEG audits, FIF epochs and prior entropy identities (if present). No files written.")
        return

    all_data = pd.concat(frames, ignore_index=True)
    if len(all_data) != EXPECTED_ALERT + EXPECTED_FATIGUE or all_data.duplicated(["recording", "event_id"]).any():
        raise RuntimeError("STOP: Wrong number of PSD events or duplicated event IDs")
    if (all_data.condition.eq("Alert").sum(), all_data.condition.eq("Fatigue").sum()) != (EXPECTED_ALERT, EXPECTED_FATIGUE):
        raise RuntimeError("STOP: Alert/Fatigue event counts differ from prior extraction")
    if not np.isfinite(all_data[PSD_COLS].to_numpy(dtype=float)).all():
        raise RuntimeError("STOP: Non-finite PSD features")
    expected = {(rec, int(e.event_id), str(e.condition))
                for rec, (_, selected) in plan.items() for e in selected.itertuples(index=False)}
    got = {(str(e.recording), int(e.event_id), str(e.condition)) for e in all_data.itertuples(index=False)}
    if expected != got or len(got) != len(all_data):
        raise RuntimeError("STOP: Exact original event identities did not match")

    per_subject_files = []
    for (recording, condition), group in all_data.groupby(["recording", "condition"], sort=True):
        file = output_dir / condition / f"{subject_id(recording)}_{recording}_{condition}.csv"
        per_subject_files.append((file, group.sort_values("event_id").copy()))
    if len(per_subject_files) != 2 * len(plan):
        raise RuntimeError(f"Expected {2 * len(plan)} output files but got {len(per_subject_files)}")
    parameter_report = {
        "source_fif_root": str(EEG_ROOT),
        "original_rt_eeg_event_audit_root": str(ORIGINAL_OUTPUT),
        "previous_entropy_identity_check": identity_check,
        "output_root": str(output_dir),
        "subjects": int(all_data.subject.nunique()), "selected_epochs": len(all_data),
        "alert_epochs": int(all_data.condition.eq("Alert").sum()),
        "fatigue_epochs": int(all_data.condition.eq("Fatigue").sum()),
        "epoch_window_seconds": "[-2, 0) before deviation onset 251/252",
        "sampling_rate_hz": FS, "samples_per_epoch": N_SAMPLES,
        "eeg_channels": N_CHANNELS, "target_labels": {"Alert": 0, "Fatigue": 1},
        "event_and_label_policy": "Unchanged original RT 5th-percentile baseline/90-second history and accepted EEG selection; no new RT labeling",
        "original_rt_limits_seconds": [0.05, 10.0],
        "artifact_limit": "original max channel peak-to-peak 150 µV",
        "psd_estimator": "scipy.signal.welch; one-sided; linear PSD density in µV²/Hz",
        "welch": {"window": "hann", "nperseg": WELCH_NPERSEG,
                   "noverlap": WELCH_NOVERLAP, "detrend": "constant",
                   "scaling": "density", "average": "mean", "frequency_resolution_hz": 1.0},
        "bands_hz_half_open": {band: list(range_) for band, range_ in BANDS.items()},
        "bandpower_formula": "P_c(B) = sum_{f_k in [lower,upper)} PSD_c(f_k) * delta_f; P(B) = mean_{30 channels} P_c(B); delta_f=1 Hz",
        "units": "Integrated bandpower in µV², ratios dimensionless",
        "ratios": {"Theta_Beta_Ratio": "Theta_Power_uV2 / Beta_Power_uV2",
                   "Theta_Alpha_Beta_Ratio": "(Theta_Power_uV2 + Alpha_Power_uV2) / Beta_Power_uV2"},
        "method_choice_notice": "Bandpower INTEGRATES PSD, rather than averaging PSD values across frequency bins. This is explicit and reproducible but not necessarily numerically identical to the manuscript's description of mean PSD.",
        "no_microstate_or_entropy_calculations": True,
        "no_epoch_reselection_or_relabeling": True,
        "error_handling": "Stop on undefined, nonfinite or invalid EEG/PSD; do not silently impute or remove events",
        "output_columns": META_COLS + PSD_COLS,
    }

    (output_dir / "Alert").mkdir(parents=True, exist_ok=True)
    (output_dir / "Fatigue").mkdir(parents=True, exist_ok=True)
    for path, tab in per_subject_files:
        tab.to_csv(path, index=False, float_format="%.12g")
    all_data.sort_values(["recording", "event_id"]).to_csv(
        output_dir / "ALL_SELECTED19_PSD_FEATURES.csv", index=False, float_format="%.12g")
    pd.DataFrame(audit_rows).sort_values(["recording", "event_id"]).to_csv(
        output_dir / "ORIGINAL_EVENT_AND_EPOCH_IDENTITY_AUDIT.csv", index=False, float_format="%.12g")
    (output_dir / "PSD_METHODS_AND_THRESHOLDS.json").write_text(
        json.dumps(parameter_report, indent=2, allow_nan=False), encoding="utf-8")
    print("\n================ PSD EXTRACTION FINISHED ================")
    print(f"{len(plan)} subjects | {len(per_subject_files)} subject/class CSVs | {len(all_data):,} epochs")
    print(f"Alert: {EXPECTED_ALERT:,} epochs -> {output_dir / 'Alert'}")
    print(f"Fatigue: {EXPECTED_FATIGUE:,} epochs -> {output_dir / 'Fatigue'}")
    print("Exact RT labels, EEG sample windows and event IDs preserved.")
    print(f"Combined features and methods saved in: {output_dir}")
    print("Existing EEG, entropy and classifier files untouched.")


def self_test() -> None:
    t = np.arange(N_SAMPLES) / FS
    eeg_uv = (2.0 * np.sin(2 * np.pi * 6 * t)
              + 1.0 * np.sin(2 * np.pi * 10 * t)
              + 0.4 * np.sin(2 * np.pi * 20 * t))
    x = np.tile(eeg_uv, (N_CHANNELS, 1)) * 1e-6
    theta, alpha, beta, tb, tab = psd_for_epoch(x)
    assert np.isclose(theta, 2.0, rtol=.04), f"Theta PSD vs theoretical power: {theta}"
    assert np.isclose(alpha, .5, rtol=.04), f"Alpha PSD vs theoretical power: {alpha}"
    assert np.isclose(beta, .08, rtol=.04), f"Beta PSD vs theoretical power: {beta}"
    assert np.isclose(tb, theta/beta, atol=1e-12)
    assert np.isclose(tab, (theta+alpha)/beta, atol=1e-12)
    scaled = psd_for_epoch(x*3.0)
    assert np.allclose(scaled[:3], np.array([theta, alpha, beta])*9, rtol=1e-10)
    assert np.allclose(scaled[3:], [tb, tab], rtol=1e-10)
    try:
        psd_for_epoch(np.zeros_like(x))
    except ValueError:
        pass
    else:
        raise AssertionError("Constant EEG wrongly accepted")
    assert len(psd_for_epoch(x)) == 5
    print("SELF-TEST PASSED: theta/alpha/beta Welch powers, scale invariance, ratios, "
          "constant-channel rejection and 30×500 epoch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg-root", type=Path, default=EEG_ROOT)
    parser.add_argument("--original-output", type=Path, default=ORIGINAL_OUTPUT)
    parser.add_argument("--entropy-reference", type=Path, default=ENTROPY_REFERENCE)
    parser.add_argument("--output", type=Path, default=PSD_OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.eeg_root.is_dir():
        raise FileNotFoundError(f"Missing EEG input root: {args.eeg_root}")
    if not args.original_output.is_dir():
        raise FileNotFoundError(f"Missing original RT/EEG selection audit root: {args.original_output}")
    out = args.output.resolve()
    for source in (args.eeg_root, args.original_output, args.entropy_reference):
        p = source.resolve()
        if out == p or out.is_relative_to(p) or p.is_relative_to(out):
            raise ValueError(f"PSD output directory must be separate from all data sources: {p}")
    print(f"INPUT EEG ROOT: {args.eeg_root}")
    print(f"ORIGINAL RT LABEL / EEG QC AUDITS: {args.original_output}")
    print(f"OPTIONAL ORIGINAL ENTROPY IDENTITY: {args.entropy_reference}")
    print(f"NEW OUTPUT: {args.output}")
    plan = build_plan(args.eeg_root, args.original_output)
    identity_status = check_previous_entropy_identity(plan, args.entropy_reference)
    extract(plan, args.output, args.validate_only, identity_status)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
