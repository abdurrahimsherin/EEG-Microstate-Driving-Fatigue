from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from numba import njit
from scipy.signal import welch

EEG_ROOT = Path(r"D:\EEG_RT_Behavior\Preprocessed_Selected_19_Files")
ORIGINAL_OUTPUT = Path(r"D:\EEG_RT_Behavior\Cao2019_ALL_62_SADNet_RT_MAX10SEC_OUTPUT")
CURRENT_ML_ROOT = Path(r"D:\EEG_RT_Behavior\Analysis\A_F")
ENTROPY_OUTPUT = Path(r"D:\EEG_RT_Behavior\Entropy_Features_Selected_19")

FS = 250.0
N_SAMPLES = 500
N_CHANNELS = 30
M = 2
R_FRAC = 0.2
FUZZY_POWER = 4
PERM_M = 5
PERM_DELAY = 4
SPECTRAL_LOW, SPECTRAL_HIGH = 1.0, 40.0
ENTROPY_COLS = [
    "Approximate_Entropy", "Sample_Entropy", "Fuzzy_Entropy",
    "Permutation_Entropy", "Spectral_Entropy",
]
META_COLS = ["subject", "recording", "event_id", "condition", "target"]
REQUIRED_AUDIT = [
    "subject", "recording", "event_id", "condition", "paper_label", "rt_valid",
    "local_rt_sec", "global_rt_sec", "alert_threshold_sec", "fatigue_threshold_sec",
    "rt_status", "eeg_selected", "eeg_exclusion_reason", "deviation_code",
    "deviation_sample", "epoch_start_sample", "epoch_stop_sample_exclusive",
]

def subject_id(recording: str) -> str:
    match = re.match(r"(?i)^s(\d+)(?:_|$)", recording)
    if not match:
        raise ValueError(f"Invalid recording name: {recording!r}")
    return f"S{int(match.group(1)):02d}"


def bool_series(x: pd.Series) -> pd.Series:
    values = x.astype(str).str.strip().str.lower()
    if not values.isin(["true", "false", "1", "0", "1.0", "0.0"]).all():
        raise ValueError(f"Unexpected boolean field values: {x.unique()[:8]}")
    return values.isin(["true", "1", "1.0"])


@njit(cache=False)
def _three_similarity_entropies(z: np.ndarray, m: int, r: float, fuzzy_n: int):
    N = len(z)
    count_m = N - m + 1
    count_mp1 = N - m
    phi_m_acc = 0.0
    phi_mp1_acc = 0.0
    B = 0.0
    A = 0.0
    fuzz_m = 0.0
    fuzz_mp1 = 0.0

    for i in range(count_m):
        cm = 0
        cmp1 = 0
        for j in range(count_m):
            d_m = 0.0
            for k in range(m):
                d = abs(z[i + k] - z[j + k])
                if d > d_m:
                    d_m = d

            if d_m <= r:
                cm += 1

            if i < count_mp1 and j < count_mp1:
                d_mp1 = max(d_m, abs(z[i + m] - z[j + m]))
                if d_mp1 <= r:
                    cmp1 += 1

                if j > i:
                    if d_m <= r:
                        B += 1.0
                        if d_mp1 <= r:
                            A += 1.0

                    mu_i = 0.0
                    mu_j = 0.0
                    for k in range(m):
                        mu_i += z[i + k]
                        mu_j += z[j + k]
                    mu_i /= m
                    mu_j /= m
                    fuzzy_distance_m = 0.0
                    for k in range(m):
                        d = abs((z[i + k] - mu_i) - (z[j + k] - mu_j))
                        if d > fuzzy_distance_m:
                            fuzzy_distance_m = d

                    mu_i_p = (mu_i*m + z[i + m]) / (m + 1)
                    mu_j_p = (mu_j*m + z[j + m]) / (m + 1)
                    fuzzy_distance_mp1 = 0.0
                    for k in range(m+1):
                        d = abs((z[i + k] - mu_i_p) - (z[j + k] - mu_j_p))
                        if d > fuzzy_distance_mp1:
                            fuzzy_distance_mp1 = d
                    fuzz_m += math.exp(-(fuzzy_distance_m ** fuzzy_n) / r)
                    fuzz_mp1 += math.exp(-(fuzzy_distance_mp1 ** fuzzy_n) / r)

        phi_m_acc += math.log(cm / count_m)
        if i < count_mp1:
            phi_mp1_acc += math.log(cmp1 / count_mp1)

    apen = phi_m_acc / count_m - phi_mp1_acc / count_mp1
    sampen = -math.log(A / B) if A > 0.0 and B > 0.0 else math.nan
    fuzzyen = math.log(fuzz_m / fuzz_mp1) if fuzz_m > 0.0 and fuzz_mp1 > 0.0 else math.nan
    return apen, sampen, fuzzyen


def permutation_entropy(z: np.ndarray) -> float:
    m, tau = PERM_M, PERM_DELAY
    width = (m - 1) * tau + 1
    starts = len(z) - width + 1
    if starts < 2:
        return float("nan")
    offsets = tau * np.arange(m)
    patterns = z[np.arange(starts)[:, None] + offsets[None, :]]
    ordinal = np.argsort(np.argsort(patterns, axis=1, kind="stable"), axis=1, kind="stable")
    encoded = (ordinal * (m ** np.arange(m, dtype=np.int64))).sum(axis=1)
    _, counts = np.unique(encoded, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log(probs)) / math.log(math.factorial(m)))


def spectral_entropy(x: np.ndarray) -> float:
    freqs, psd = welch(
        x, fs=FS, window="hann", nperseg=250, noverlap=125,
        detrend="constant", scaling="density", average="mean",
    )
    mask = (freqs >= SPECTRAL_LOW) & (freqs <= SPECTRAL_HIGH)
    power = psd[mask]
    total = float(power.sum())
    if len(power) < 2 or not np.isfinite(total) or total <= 0:
        return float("nan")
    probs = power / total
    positive = probs > 0
    return float(-np.sum(probs[positive] * np.log(probs[positive])) / math.log(len(probs)))


def entropy_for_epoch(eeg_volts: np.ndarray) -> list[float]:
    if eeg_volts.shape != (N_CHANNELS, N_SAMPLES):
        raise ValueError(f"Expected EEG shape (30,500), found {eeg_volts.shape}")
    if not np.isfinite(eeg_volts).all():
        raise ValueError("Non-finite EEG samples (must not silently remove or impute)")
    per_channel = np.empty((N_CHANNELS, 5), dtype=np.float64)
    eeg_uv = eeg_volts * 1e6
    for ch in range(N_CHANNELS):
        x = np.ascontiguousarray(eeg_uv[ch], dtype=np.float64)
        sd = float(np.std(x, ddof=0))
        if not np.isfinite(sd) or sd < 1e-10:
            raise ValueError(f"Constant / nearly-constant EEG channel index {ch}, sd={sd}")
        z = np.ascontiguousarray((x - np.mean(x)) / sd)
        a, s, f = _three_similarity_entropies(z, M, R_FRAC, FUZZY_POWER)
        p = permutation_entropy(z)
        sp = spectral_entropy(x)
        per_channel[ch] = (a, s, f, p, sp)
    if not np.isfinite(per_channel).all():
        bad = np.where(~np.isfinite(per_channel))
        raise ValueError(
            f"Undefined entropy (e.g. zero SampEn matches); channels={bad[0].tolist()}, "
            f"features={[ENTROPY_COLS[j] for j in bad[1]]}. "
            "Do not replace undefined entropy by zero; inspect epoch or revise "
            "predeclared settings for the entire dataset."
        )
    return per_channel.mean(axis=0).tolist()


def _validate_rt_label(row: pd.Series) -> None:
    cond = str(row["condition"])
    if cond not in ("Alert", "Fatigue"):
        raise ValueError(f"Unexpected selected condition {cond!r}")
    if str(row["rt_status"]) != "valid":
        raise ValueError("Selected epoch does not have a structurally valid RT")
    rt = float(row["local_rt_sec"])
    grt = float(row["global_rt_sec"])
    at = float(row["alert_threshold_sec"])
    ft = float(row["fatigue_threshold_sec"])
    if not all(map(np.isfinite, [rt, grt, at, ft])) or not 0.05 <= rt <= 10.0:
        raise ValueError("Selected event has invalid RT history/threshold")
    if cond == "Alert":
        valid = (int(row["paper_label"]) == 2 and rt < at and grt < at
                 and not np.isclose(rt, at, atol=1e-12, rtol=0.)
                 and not np.isclose(grt, at, atol=1e-12, rtol=0.))
    else:
        valid = (int(row["paper_label"]) == 1 and rt > ft and grt > ft
                 and not np.isclose(rt, ft, atol=1e-12, rtol=0.)
                 and not np.isclose(grt, ft, atol=1e-12, rtol=0.))
    if not valid:
        raise ValueError(f"Original RT labeling integrity failed at event {row['event_id']}")


def _read_audit(original_dir: Path, recording: str) -> pd.DataFrame:
    path = original_dir / "recordings" / recording / "ALL_EVENTS_RT_AND_EEG_SELECTION.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Original event-selection manifest missing: {path}\n"
            "This is required to guarantee EXACT original epochs; do not relabel."
        )
    df = pd.read_csv(path, low_memory=False)
    missing = set(REQUIRED_AUDIT) - set(df.columns)
    if missing:
        raise ValueError(f"Original audit {path} lacks columns: {sorted(missing)}")
    if df["event_id"].duplicated().any() or df["event_id"].isna().any():
        raise ValueError(f"Duplicate/missing original event ID in {path}")
    if not df["recording"].astype(str).eq(recording).all():
        raise ValueError(f"Audit recording mismatch {path}")
    if not df["subject"].astype(str).str.upper().eq(subject_id(recording)).all():
        raise ValueError(f"Audit subject mismatch {path}")
    chosen = df.loc[bool_series(df["eeg_selected"])].copy()
    if not bool_series(chosen["rt_valid"]).all():
        raise ValueError(f"Invalid selected RT in {recording}")
    if not chosen["eeg_exclusion_reason"].astype(str).eq("accepted").all():
        raise ValueError(f"Selected EEG was not accepted in {recording}")
    for _, row in chosen.iterrows():
        _validate_rt_label(row)
        if int(row["deviation_code"]) not in (251, 252):
            raise ValueError("Invalid lane deviation trigger")
        stop = int(row["epoch_stop_sample_exclusive"])
        start = int(row["epoch_start_sample"])
        if stop - start != N_SAMPLES or stop != int(row["deviation_sample"]):
            raise ValueError(f"Wrong epoch anchor or duration: {recording}, event={row.event_id}")
    if chosen.duplicated(["recording", "event_id"]).any():
        raise ValueError(f"Repeated selected event in {recording}")
    return chosen


def load_cohort(eeg_root: Path, original_dir: Path, optional_ml_root: Path):
    folders = sorted(p for p in eeg_root.iterdir() if p.is_dir())
    if len(folders) != 19:
        raise RuntimeError(
            f"Expected 19 selected-subject folders in {eeg_root}, found {len(folders)}"
        )
    names = {p.name for p in folders}
    if len({subject_id(n) for n in names}) != 19:
        raise RuntimeError("Expected one selected recording per subject")

    requested = {}
    count = Counter()
    for rec in sorted(names):
        if not (eeg_root / rec / 'cleaned_continuous_raw.fif').is_file():
            raise FileNotFoundError(f"Missing cleaned EEG FIF for {rec}")
        chosen = _read_audit(original_dir, rec)
        for row in chosen.itertuples(index=False):
            cond = str(row.condition)
            key = (rec, int(row.event_id), cond)
            if key in requested:
                raise RuntimeError(f"Duplicate original accepted event {key}")
            requested[key] = f"{subject_id(rec)}_{rec}_{cond}.csv"
            count[cond] += 1

    print("ORIGINAL AUDIT COHORT:", dict(count), flush=True)
    if count['Alert'] != 1592 or count['Fatigue'] != 1066 or len(requested) != 2658:
        raise RuntimeError(
            f"Original audits for these selected recordings contain {dict(count)} "
            "accepted epochs, not the expected 1,592 Alert and 1,066 Fatigue "
            "(2,658 total). STOP: do not assume these are identical to the "
            "previous 33-feature ML cohort. Check the audit directory and "
            "the selected recording identities before proceeding."
        )
    for rec in names:
        if not any(k[0] == rec and k[2] == 'Alert' for k in requested):
            raise RuntimeError(f'No accepted Alert trials in {rec}')
        if not any(k[0] == rec and k[2] == 'Fatigue' for k in requested):
            raise RuntimeError(f'No accepted Fatigue trials in {rec}')

    available = {}
    for cond, target in [('Alert', 0), ('Fatigue', 1)]:
        d = optional_ml_root / cond
        csvs = sorted(d.glob('*.csv')) if d.is_dir() else []
        available[cond] = csvs
    if not available['Alert'] and not available['Fatigue']:
        print('INFO: Old ML CSV files absent; deriving epoch identities ' 
              'directly from the original RT + EEG selection audits.', flush=True)
    elif len(available['Alert']) == 19 and len(available['Fatigue']) == 19:
        seen = set()
        for cond, target in [('Alert', 0), ('Fatigue', 1)]:
            for csv in available[cond]:
                tab = pd.read_csv(csv, low_memory=False)
                needed = {'subject', 'recording', 'event_id', 'condition', 'target'}
                if not needed.issubset(tab.columns):
                    raise ValueError(f'{csv}: missing {needed-set(tab.columns)}')
                for row in tab.itertuples(index=False):
                    rec = str(row.recording)
                    key = (rec, int(row.event_id), str(row.condition))
                    if key in seen:
                        raise ValueError(f'Duplicate old ML event: {key}')
                    if key not in requested or row.condition != cond or int(row.target) != target:
                        raise RuntimeError(f'Old ML CSV event/label mismatch: {key}')
                    if str(row.subject).upper() != subject_id(rec):
                        raise RuntimeError(f'Old ML subject mismatch: {csv}')
                    seen.add(key)
        if seen != set(requested):
            raise RuntimeError('Old ML CSVs do not match the original accepted EEG epochs')
        print('INFO: Previous 19+19 ML CSVs verified against original event IDs.',flush=True)
    else:
        print('INFO: Incomplete old ML CSV set found; skipping optional CSV ' 
              'comparison and using the original audits only.', flush=True)

    return names, requested


def prepare_event_plan(
    names: set[str], requested: dict | None, eeg_root: Path, original_dir: Path,
):
    plan = {}
    observed = set()
    for i, rec in enumerate(sorted(names), 1):
        fif = eeg_root / rec / "cleaned_continuous_raw.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"Missing cleaned original EEG file: {fif}")
        chosen = _read_audit(original_dir, rec)
        if requested is not None:
            chosen = chosen.loc[
                [(rec, int(eid), cond) in requested for eid, cond in
                 zip(chosen.event_id, chosen.condition)]
            ].copy()
        chosen = chosen.sort_values(["epoch_start_sample", "event_id"]).reset_index(drop=True)
        for row in chosen.itertuples(index=False):
            key = (rec, int(row.event_id), str(row.condition))
            if key in observed:
                raise ValueError(f"Duplicate selected epoch: {key}")
            observed.add(key)
        plan[rec] = (fif, chosen)
        count_a = int(chosen.condition.eq("Alert").sum())
        count_f = int(chosen.condition.eq("Fatigue").sum())
        print(f"[{i:02d}/{len(names)}] {rec}: Alert={count_a}, Fatigue={count_f}", flush=True)

    if requested is not None and observed != set(requested):
        missing = sorted(set(requested) - observed)
        extra = sorted(observed - set(requested))
        raise ValueError(f"Cohort epoch mismatch. Missing keys: {missing[:12]}; extra: {extra[:12]}")
    n_a = sum(int(t.condition.eq("Alert").sum()) for _, t in plan.values())
    n_f = sum(int(t.condition.eq("Fatigue").sum()) for _, t in plan.values())
    print(f"\nEXACT-EPOCH MANIFEST VALIDATED: recordings={len(plan)}; "
          f"subjects={len({subject_id(s) for s in plan})}; "
          f"Alert={n_a:,}, Fatigue={n_f:,}, total={n_a+n_f:,}", flush=True)
    if not observed:
        raise ValueError("No originally selected Alert/Fatigue EEG events")
    return plan


def validate_annotation_alignment(raw, tab: pd.DataFrame, rec: str):
    deviations = {}
    for ann in raw.annotations:
        desc = str(ann["description"]).strip()
        cleaned = re.sub(r"^(?:Stimulus|Response|Event|Marker|Trigger)\s*[/_:**\-**]?\s*"
                         r"(?:S|R)?\s*[/_:**\-**]?\s*", "", desc, flags=re.I)
        if not re.fullmatch(r"0*25[1-4]", cleaned):
            continue
        code = int(cleaned)
        if code not in (251, 252):
            continue
        sec = float(ann["onset"]) - float(raw.first_time)
        sample = int(round(sec * FS))
        deviations.setdefault(sample, set()).add(code)
    for row in tab.itertuples(index=False):
        sample = int(row.deviation_sample)
        if int(row.deviation_code) not in deviations.get(sample, set()):
            raise ValueError(f"{rec} event {row.event_id}: annotation marker mismatch "
                             f"at sample {sample}. Original FIF may have changed.")


def extract(plan, requested, eeg_root: Path, original_dir: Path, output_dir: Path, validate_only: bool):
    if not validate_only and output_dir.exists() and any(output_dir.rglob("*")):
        raise FileExistsError(
            f"Output folder is not empty: {output_dir}. "
            "To prevent overwriting previous results, provide --output with a NEW empty folder."
        )
    all_frames = []
    identity_rows = []
    print("\nVerifying 19 FIF files, original event positions and labels...", flush=True)
    for i, (rec, (fif, selected)) in enumerate(sorted(plan.items()), 1):
        raw = mne.io.read_raw_fif(str(fif), preload=False, verbose="ERROR")
        if not np.isclose(raw.info["sfreq"], FS, atol=1e-6):
            raise ValueError(f"{rec}: Expected 250 Hz, found {raw.info['sfreq']}")
        if len(raw.ch_names) != N_CHANNELS or any(ch_type != 'eeg' for ch_type in raw.get_channel_types()):
            raise ValueError(f"{rec}: Expected 30 EEG-only scalp channels")
        if raw.info['bads']:
            raise ValueError(f"{rec}: Unresolved bad channels {raw.info['bads']}")
        if any(int(v) < 0 for v in selected.epoch_start_sample):
            raise ValueError(f"{rec}: Negative epoch start")
        if any(int(v) > raw.n_times for v in selected.epoch_stop_sample_exclusive):
            raise ValueError(f"{rec}: Epoch beyond EEG recording")
        validate_annotation_alignment(raw, selected, rec)
        if validate_only:
            print(f"  [{i:02d}/{len(plan)}] {rec}: {len(selected)} event markers VERIFIED", flush=True)
            continue

        rows = []
        for j, event in enumerate(selected.itertuples(index=False), 1):
            a, b = int(event.epoch_start_sample), int(event.epoch_stop_sample_exclusive)
            x = raw.get_data(start=a, stop=b, picks='eeg')
            if x.shape != (N_CHANNELS, N_SAMPLES) or not np.isfinite(x).all():
                raise ValueError(f"{rec} event={event.event_id}: Nonfinite or incorrectly sized EEG epoch")
            peak_to_peak_uv = float(np.max(np.ptp(x, axis=1)) * 1e6)
            if peak_to_peak_uv > 150.0 + 1e-8:
                raise ValueError(f"{rec} event={event.event_id}: Prior EEG 150-uV QC no longer passes")
            try:
                features = entropy_for_epoch(x)
            except ValueError as exc:
                raise ValueError(f"{rec} event_id={event.event_id}, condition={event.condition}: {exc}") from exc
            row = dict(subject=subject_id(rec), recording=rec,
                       event_id=int(event.event_id), condition=str(event.condition),
                       target=0 if event.condition == 'Alert' else 1)
            row.update(dict(zip(ENTROPY_COLS, features)))
            rows.append(row)
            identity_rows.append(dict(
                subject=subject_id(rec), recording=rec, event_id=int(event.event_id),
                condition=str(event.condition), target=row['target'],
                deviation_code=int(event.deviation_code),
                deviation_sample=int(event.deviation_sample),
                epoch_start_sample=a, epoch_stop_sample_exclusive=b,
                local_rt_sec=float(event.local_rt_sec),
                global_rt_sec=float(event.global_rt_sec),
                max_channel_ptp_uv=peak_to_peak_uv,
            ))
            if j % 25 == 0 or j == len(selected):
                print(f"  [{i:02d}/{len(plan)}] {rec}: {j}/{len(selected)} entropy epochs", flush=True)
        all_frames.append(pd.DataFrame(rows, columns=META_COLS + ENTROPY_COLS))
    if validate_only:
        print("\nVALIDATION PASSED: All 19 cleaned FIFs and original event markers match. Files saved: 0")
        return

    table = pd.concat(all_frames, ignore_index=True)
    obtained = {(str(r), int(e), str(c)) for r, e, c in
                zip(table.recording, table.event_id, table.condition)}
    if obtained != set(requested) or table.duplicated(["recording", "event_id"]).any():
        raise RuntimeError("FAIL: original audit event identity not exactly reproduced")
    if not np.isfinite(table[ENTROPY_COLS].to_numpy(dtype=float)).all():
        raise RuntimeError("FAIL: nonfinite entropy feature")
    if len(table) != 2658 or int(table.condition.eq('Alert').sum()) != 1592 or int(table.condition.eq('Fatigue').sum()) != 1066:
        raise RuntimeError("FAIL: number of epochs/classes changed unexpectedly")
    if table.recording.nunique() != 19 or table.subject.nunique() != 19:
        raise RuntimeError("FAIL: subject/recording count changed unexpectedly")

    outputs = []
    for (rec, cond), group in table.groupby(["recording", "condition"], sort=True):
        names = {requested[(rec, int(eid), cond)] for eid in group.event_id}
        if len(names) != 1:
            raise ValueError(f"Existing file names not uniquely determined for {rec}/{cond}")
        filename = names.pop()
        outputs.append((output_dir / cond / filename, group.copy().sort_values('event_id')))
    if len(outputs) != 38:
        raise RuntimeError(f"Expected 38 subject/class files, found {len(outputs)}")

    parameters = dict(
        input_fif_root=str(eeg_root), original_rt_selection_manifests=str(original_dir),
        optional_identity_reference_csv_root=str(CURRENT_ML_ROOT), output_root=str(output_dir),
        epochs=int(len(table)), alert=int(table.condition.eq('Alert').sum()),
        fatigue=int(table.condition.eq('Fatigue').sum()),
        subjects=int(table.subject.nunique()), recordings=int(table.recording.nunique()),
        n_channels=N_CHANNELS, fs_hz=FS, samples_per_epoch=N_SAMPLES,
        epoch_window='[-2,0) seconds before 251/252 lane deviation',
        target_labels={'Alert':0, 'Fatigue':1},
        original_event_selection_is_authoritative=True,
        no_new_behavioral_labeling=True,
        no_new_epoch_selection=True,
        channels_reduction='Arithmetic mean of entropy calculated independently on each of 30 channels',
        entropy_features=ENTROPY_COLS,
        definitions={
            'Approximate_Entropy':'m=2; r=0.2 * per-channel epoch SD; Chebyshev; self matches included; Phi2-Phi3; natural log',
            'Sample_Entropy':'m=2; r=0.2 * per-channel epoch SD; same N-m positions at both dimensions; no self matches; -ln(A/B)',
            'Fuzzy_Entropy':'m=2, exponent n=4; centered embedded vectors; exp(-(d**4)/0.2) for SD-normalized samples; ln(phi2/phi3)',
            'Permutation_Entropy':'dimension 5; delay 4 samples; ordinal Shannon entropy normalized by ln(5!)',
            'Spectral_Entropy':'Welch PSD 1-40 Hz inclusive; Hann 250-sample, 125 overlap; normalized Shannon divided by ln(40)',
        },
        scaling='ApEn/SampEn/FuzzyEn in nats; PermEn/SpecEn normalized to 0..1',
        undefined_values='Stop with an error; never impute or drop an original epoch',
        no_microstate_analysis=True,
    )

    (output_dir / "Alert").mkdir(parents=True, exist_ok=True)
    (output_dir / "Fatigue").mkdir(parents=True, exist_ok=True)
    for file, group in outputs:
        group.to_csv(file, index=False, float_format='%.12g')
    table.sort_values(["recording", "event_id"]).to_csv(
        output_dir / "ALL_SELECTED19_ENTROPY_FEATURES.csv", index=False, float_format='%.12g'
    )
    pd.DataFrame(identity_rows).sort_values(["recording", "event_id"]).to_csv(
        output_dir / "ORIGINAL_EVENT_AND_EPOCH_IDENTITY_AUDIT.csv",
        index=False, float_format='%.12g'
    )
    (output_dir / "ENTROPY_METHODS_AND_THRESHOLDS.json").write_text(
        json.dumps(parameters, indent=2), encoding='utf-8'
    )
    print("\n================ EXTRACTION FINISHED ================")
    print(f"Subjects: {table.subject.nunique()} | recordings: {table.recording.nunique()}")
    print(f"Alert:  {int(table.condition.eq('Alert').sum()):,} epochs -> {output_dir / 'Alert'}")
    print(f"Fatigue:{int(table.condition.eq('Fatigue').sum()):,} epochs -> {output_dir / 'Fatigue'}")
    print(f"Per-subject files: {len(outputs)} | Total epochs: {len(table):,}")
    print(f"Output root: {output_dir}")
    print("All original FIF files and classifier CSVs untouched.")


def self_test():
    rng = np.random.default_rng(2)
    x = rng.normal(size=40)
    z = (x - x.mean())/x.std()
    m, r = 2, 0.2
    a, s, f = _three_similarity_entropies(z, m, r, FUZZY_POWER)
    def apen_reference(x, order, tol):
        N = len(x)
        def phi(mm):
            rows = np.array([x[i:i+mm] for i in range(N-mm+1)])
            d = np.max(np.abs(rows[:,None,:]-rows[None,:,:]), axis=2)
            return float(np.mean(np.log(np.mean(d <= tol,axis=1))))
        return phi(order)-phi(order+1)
    a_ref = apen_reference(z,m,r)
    if not np.isclose(a,a_ref,atol=1e-10):
        raise AssertionError(f"ApEn mismatch {a} != {a_ref}")
    starts = len(z)-m
    r2 = np.array([z[i:i+m] for i in range(starts)])
    r3 = np.array([z[i:i+m+1] for i in range(starts)])
    d2 = np.max(np.abs(r2[:,None,:]-r2[None,:,:]),axis=2)
    d3 = np.max(np.abs(r3[:,None,:]-r3[None,:,:]),axis=2)
    mask = np.triu(np.ones((starts,starts),dtype=bool),k=1)
    b = int(np.count_nonzero((d2<=r)&mask))
    aa = int(np.count_nonzero((d3<=r)&mask))
    s_ref = -np.log(aa/b) if aa and b else np.nan
    if not (np.isclose(s,s_ref,atol=1e-10) or (np.isnan(s) and np.isnan(s_ref))):
        raise AssertionError(f"SampEn mismatch {s} != {s_ref}")
    r2 = r2-r2.mean(axis=1,keepdims=True)
    r3 = r3-r3.mean(axis=1,keepdims=True)
    q2 = np.max(np.abs(r2[:,None,:]-r2[None,:,:]),axis=2)
    q3 = np.max(np.abs(r3[:,None,:]-r3[None,:,:]),axis=2)
    fuzz2=np.exp(-(q2**4)/r)[mask].sum()
    fuzz3=np.exp(-(q3**4)/r)[mask].sum()
    f_ref = np.log(fuzz2/fuzz3)
    if not np.isclose(f,f_ref,atol=1e-10):
        raise AssertionError(f"FuzzyEn mismatch {f} != {f_ref}")
    t = np.arange(500,dtype=float)
    if permutation_entropy(t)>1e-12:
        raise AssertionError("Monotonic signal should have zero permutation entropy")
    tone = np.sin(2*np.pi*10*np.arange(500)/FS)
    if not 0.0 <= spectral_entropy(tone) <= 1.0:
        raise AssertionError("Spectral entropy outside [0,1]")
    y = rng.normal(size=(N_CHANNELS, N_SAMPLES))*5e-6
    features = entropy_for_epoch(y)
    if not all(np.isfinite(features)) or len(features)!=5:
        raise AssertionError("Invalid full-epoch entropy")
    print("SELF-TEST PASSED: ApEn/SampEn/FuzzyEn exact independent references; "
          "PE/SpecEn invariants; 30-channel EEG epoch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eeg-root', type=Path, default=EEG_ROOT)
    parser.add_argument('--original-output', type=Path, default=ORIGINAL_OUTPUT)
    parser.add_argument('--current-ml-root', type=Path, default=CURRENT_ML_ROOT)
    parser.add_argument('--output', type=Path, default=ENTROPY_OUTPUT)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    if not args.eeg_root.is_dir():
        raise FileNotFoundError(f'Missing 19-subject EEG root: {args.eeg_root}')
    print(f'INPUT EEG ROOT: {args.eeg_root}')
    print(f'ORIGINAL LABEL/EEG QC AUDITS: {args.original_output}')
    print(f'OPTIONAL ML CSV identity cross-check: {args.current_ml_root}')
    print(f'OUTPUT (separate Alert/Fatigue): {args.output}')

    input_dirs = [args.eeg_root, args.original_output, args.current_ml_root,
                  args.current_ml_root/'Alert', args.current_ml_root/'Fatigue']
    output_resolved = args.output.resolve()
    if any(output_resolved == p.resolve() or output_resolved.is_relative_to(p.resolve()) for p in input_dirs):
        raise ValueError('Output must be OUTSIDE all input folders; inputs are read-only')

    names, requested = load_cohort(args.eeg_root, args.original_output, args.current_ml_root)
    plan = prepare_event_plan(names, requested, args.eeg_root, args.original_output)
    extract(plan, requested, args.eeg_root, args.original_output, args.output, args.validate_only)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'\nERROR: {exc}', file=sys.stderr)
        raise
