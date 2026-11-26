from __future__ import annotations
import argparse
import gc
import hashlib
import inspect
import json
import re
import sys
import traceback
from pathlib import Path
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from mne.preprocessing import ICA
DATA_ROOT = Path(r"D:\EEG_RT_Behavior\Raw_Cao2019")
OUT_ROOT = Path(r"D:\EEG_RT_Behavior\Cao2019_Preprocessed_All_ICA_Fixed")
TARGET_SFREQ = 250.0
ANALYSIS_PASSBAND = (0.1, 40.0)
ICA_PASSBAND = (1.0, 100.0)
MAX_PYPREP_SECONDS = 600.0
RANDOM_SEED = 42
ICLABEL_THRESHOLD = 0.90
REJECT_CLASSES = ("eye blink", "muscle artifact")
IC_CLASSES = ("brain", "muscle artifact", "eye blink", "heart beat",
              "line noise", "channel noise", "other")
MAX_BAD_CHANNELS = 7
MIN_ICA_GOOD_CHANNELS = 12
EXCLUDE_NAMES = {"A1", "A2", "M1", "M2", "TP9", "TP10", "CB1", "CB2",
                 "VEHICLEPOSITION", "STATUS", "TRIGGER"}
VERSION = "cao2019_all_sessions_same_tested_pipeline_ica_plotfix_v1"


def save_json(path: Path, obj):
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, np.ndarray)):
            return [clean(x) for x in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, (float, np.floating)):
            x = float(value)
            return x if np.isfinite(x) else None
        if isinstance(value, Path):
            return str(value)
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=2, allow_nan=False), encoding="utf-8")


def subject_from_name(stem: str):
    m = re.match(r"(?i)^s(\d+)(?:_|$)", stem)
    return f"S{int(m.group(1)):02d}" if m else "UNKNOWN"


def clean_channel_label(label):
    return re.sub(r"[\s_]+", "", label.upper().strip())


def choose_scalp_channels(raw):
    scalp = [ch for ch, typ in zip(raw.ch_names, raw.get_channel_types())
             if typ == "eeg" and clean_channel_label(ch) not in EXCLUDE_NAMES]
    if len(scalp) != 30:
        raise ValueError(
            f"Expected exactly 30 scalp channels; found {len(scalp)}: {scalp}. "
            "Review channel types/identities; do not silently guess channels.")
    return scalp


def set_montage_safely(raw):
    current = raw.get_montage()
    positions = current.get_positions()["ch_pos"] if current is not None else {}
    good = all(ch in positions and np.isfinite(positions[ch]).all()
               and np.linalg.norm(positions[ch]) > 0 for ch in raw.ch_names)
    if good:
        return "original EEGLAB electrode coordinates"
    available = set(mne.channels.get_builtin_montages())
    montage_name = "colin27_1020" if "colin27_1020" in available else "standard_1020"
    montage = mne.channels.make_standard_montage(montage_name)
    known = {name.casefold() for name in montage.ch_names}
    missing = [name for name in raw.ch_names if name.casefold() not in known]
    if missing:
        raise ValueError(f"Cannot place electrodes {missing} on {montage_name}. "
                         "Correct montage before continuing.")
    raw.set_montage(montage, match_case=False, on_missing="raise")
    return f"FALLBACK {montage_name}: actual cap coordinates must be verified"


def load_manual_decisions(path, recording, names):
    if path is None:
        return set(), set()
    if not path.is_file():
        raise FileNotFoundError(f"Manual bad-channel CSV not found: {path}")
    data = pd.read_csv(path)
    required = {"recording", "channel", "decision"}
    if not required.issubset(data.columns):
        raise ValueError(f"Manual decisions CSV requires columns: {sorted(required)}")
    data = data[data.recording.astype(str).str.lower() == recording.lower()]
    name_map = {ch.upper(): ch for ch in names}
    bad, good = set(), set()
    for row in data.itertuples(index=False):
        key = str(row.channel).strip().upper()
        if key not in name_map:
            raise ValueError(f"Unknown manual channel '{row.channel}' in {recording}")
        ch = name_map[key]
        decision = str(row.decision).strip().lower()
        if decision == "bad":
            bad.add(ch)
        elif decision == "good":
            good.add(ch)
        else:
            raise ValueError(f"Unknown manual decision '{decision}' in {recording}")
    if bad & good:
        raise ValueError(f"Conflicting bad/good decisions: {sorted(bad & good)}")
    return bad, good


def detect_line_frequency(raw, policy):
    if policy == "none":
        return None, {"policy": "none", "chosen_hz": None}
    if policy in ("50", "60"):
        return float(policy), {"policy": "manual", "chosen_hz": float(policy)}
    fs = float(raw.info["sfreq"])
    if fs <= 125:
        raise ValueError("Sampling frequency must exceed 125 Hz for this detection")
    n = min(int(10 * fs), raw.n_times)
    starts = np.unique(np.rint(np.linspace(0, raw.n_times - n, 5)).astype(int))
    eeg = mne.pick_types(raw.info, eeg=True, exclude=[])
    chunks = [raw.get_data(picks=eeg, start=int(s), stop=int(s + n)) for s in starts]
    spectra = []
    for x in chunks:
        freq, power = welch(x, fs=fs, nperseg=min(int(4 * fs), x.shape[1]), axis=-1)
        spectra.append(np.median(power, axis=0))
    spectrum = np.median(np.stack(spectra), axis=0)
    scores = {}
    for hz in (50., 60.):
        target = (freq >= hz - .5) & (freq <= hz + .5)
        near = ((freq >= hz - 4) & (freq <= hz - 1.5)) | ((freq >= hz + 1.5) & (freq <= hz + 4))
        scores[str(int(hz))] = (float(np.max(spectrum[target]) / max(np.median(spectrum[near]), 1e-25))
                                if target.any() and near.any() else 0.)
    best = max((50., 60.), key=lambda x: scores[str(int(x))])
    chosen = best if scores[str(int(best))] >= 5 else None
    return chosen, {"policy": "auto", "chosen_hz": chosen, "scores": scores,
                    "ratio_threshold": 5.0,
                    "interpretation": "PSD heuristic; inspect before asserting mains frequency"}


def representative_prep_data(raw):
    sf = float(raw.info["sfreq"])
    max_n = int(round(MAX_PYPREP_SECONDS * sf))
    if raw.n_times <= max_n:
        return raw.copy(), "entire_recording"
    section_n = max_n // 10
    starts = np.rint(np.linspace(0, raw.n_times - section_n, 10)).astype(int)
    data = np.concatenate([raw.get_data(start=int(s), stop=int(s + section_n))
                           for s in starts], axis=1)
    sample = mne.io.RawArray(data, raw.info.copy(), verbose="ERROR")
    sample.set_annotations(mne.Annotations([], [], []))
    return sample, "10 discontiguous evenly spaced 60-second blocks; junctions are artificial"


def detect_bad_channels(prep_unreferenced, out):
    try:
        from pyprep import NoisyChannels
    except ImportError as exc:
        raise RuntimeError("Missing PyPREP. Install with: python -m pip install pyprep") from exc
    con = inspect.signature(NoisyChannels)
    finder_method = inspect.signature(NoisyChannels.find_all_bads)
    if ("ransac" not in con.parameters or "ransac" not in finder_method.parameters
            or "correlation" not in con.parameters or "correlation" not in finder_method.parameters):
        raise RuntimeError("PyPREP API does not expose explicit RANSAC/correlation settings; aborting")
    sampled, method = representative_prep_data(prep_unreferenced)
    try:
        finder = NoisyChannels(sampled, random_state=RANDOM_SEED,
                               ransac=False, correlation=True)
        finder.find_all_bads(ransac=False, correlation=True)
        candidates = sorted(set(finder.get_bads()))
        reasons = finder.get_bads(as_dict=True)
        records = []
        for ch in prep_unreferenced.ch_names:
            criteria = [k for k, val in reasons.items() if k != "bad_all" and ch in val]
            records.append({"channel": ch, "candidate_bad": ch in candidates,
                            "reasons": ";".join(sorted(criteria))})
        pd.DataFrame(records).to_csv(out / "bad_channel_detection.csv", index=False)
        save_json(out / "pyprep_audit.json", {"candidate_bad_channels": candidates,
                    "subsample_method": method, "RANSAC": False, "correlation": True,
                    "review_required": True,
                    "note": "PyPREP candidate flags are not definitive electrode diagnoses."})
        return candidates, reasons, method
    finally:
        del sampled


def estimate_ica_rank(raw):
    good = mne.pick_types(raw.info, eeg=True, exclude="bads")
    rank = int(mne.compute_rank(raw, rank=None, tol="auto", verbose="ERROR")["eeg"])
    if not 2 <= rank <= len(good):
        raise RuntimeError(f"Invalid ICA rank {rank}, good channels {len(good)}")
    return rank


def get_iclabel_probs(prep_branch, ica, backend):
    try:
        from mne_icalabel.iclabel import iclabel_label_components
    except ImportError as exc:
        raise RuntimeError("Missing MNE-ICALabel. Install with: python -m pip install mne-icalabel onnxruntime") from exc
    probabilities = iclabel_label_components(prep_branch, ica, inplace=True,
                                              backend=None if backend == "auto" else backend)
    proba = np.asarray(probabilities, dtype=float)
    if proba.shape != (ica.n_components_, len(IC_CLASSES)) or not np.isfinite(proba).all():
        raise RuntimeError(f"Unexpected ICLabel array shape {proba.shape}")
    return proba


def save_ica_maps(ica, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for i, start in enumerate(range(0, ica.n_components_, 16), 1):
        picks = list(range(start, min(start + 16, ica.n_components_)))
        figs = ica.plot_components(picks=picks, show=False)
        for j, fig in enumerate(figs if isinstance(figs, (list, tuple)) else [figs], 1):
            fig.savefig(out / f"ica_component_maps_{i:02d}_{j:02d}.png",
                        dpi=140, bbox_inches="tight")
            plt.close(fig)


def dependency_check():
    import scipy
    import sklearn
    from pyprep import NoisyChannels
    from mne_icalabel.iclabel import iclabel_label_components
    print("MNE", mne.__version__, "NumPy", np.__version__,
          "SciPy", scipy.__version__, "scikit-learn", sklearn.__version__)
    print("PyPREP:", NoisyChannels.__module__, "ICLabel:", iclabel_label_components.__module__)
    print("NOTE: ICLabel additionally requires a working torch or onnxruntime backend.")


def process_one(path, output_root, args):
    rid = path.stem
    out = output_root / rid
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "PREPROCESSING_COMPLETE.json"
    target = out / "cleaned_continuous_raw.fif"
    source_stat = path.stat()
    run_config = {"version": VERSION, "sfreq": TARGET_SFREQ,
                  "analysis_band": list(ANALYSIS_PASSBAND),
                  "ica_band": list(ICA_PASSBAND), "line_freq_policy": args.line_freq,
                  "iclabel_threshold": ICLABEL_THRESHOLD, "iclabel_backend": args.iclabel_backend,
                  "manual_csv": str(args.manual_bads) if args.manual_bads else None,
                  "manual_csv_sha256": (hashlib.sha256(args.manual_bads.read_bytes()).hexdigest()
                                         if args.manual_bads and args.manual_bads.is_file() else None)}
    if not args.force and marker.is_file() and target.is_file():
        try:
            completed = json.loads(marker.read_text(encoding="utf-8"))
            if (completed.get("source_size") == source_stat.st_size
                and completed.get("source_mtime_ns") == source_stat.st_mtime_ns
                and completed.get("config") == run_config):
                print(f"SKIP existing: {rid}", flush=True)
                return {"recording": rid, "subject": subject_from_name(rid), "status": "skipped"}
        except (ValueError, OSError):
            pass
    if marker.exists():
        marker.unlink()
    raw = None; prep = None; main = None
    try:
        raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
        original_channels = list(raw.ch_names)
        source_sfreq = float(raw.info["sfreq"])
        source_samples = int(raw.n_times)
        source_events = pd.DataFrame({"onset_sec": np.asarray(raw.annotations.onset),
                                      "duration_sec": np.asarray(raw.annotations.duration),
                                      "description": np.asarray(raw.annotations.description)})
        source_events.to_csv(out / "original_event_annotations.csv", index=False)
        selected = choose_scalp_channels(raw)
        removed = [ch for ch in raw.ch_names if ch not in selected]
        raw.pick(selected)
        montage_source = set_montage_safely(raw)
        if abs(float(raw.info["sfreq"]) - TARGET_SFREQ) > 1e-9:
            raw.resample(TARGET_SFREQ, npad="auto", verbose="ERROR")
        expected = int(raw.n_times)
        sf = float(raw.info["sfreq"])
        original_annotations_count = len(raw.annotations)
        original_annotation_onsets = np.asarray(raw.annotations.onset, dtype=float)
        original_annotation_descriptions = list(raw.annotations.description)
        chosen_line, line_report = detect_line_frequency(raw, args.line_freq)
        save_json(out / "line_frequency_audit.json", line_report)
        prep = raw.copy().filter(*ICA_PASSBAND, verbose="ERROR")
        if chosen_line is not None:
            prep.notch_filter([chosen_line], verbose="ERROR")
        automatic, reasons, subset_description = detect_bad_channels(prep, out)
        manual_bad, manual_good = load_manual_decisions(args.manual_bads, rid, raw.ch_names)
        bads = sorted((set(automatic) | manual_bad) - manual_good)
        if len(bads) > MAX_BAD_CHANNELS:
            raise RuntimeError(f"{len(bads)} bad channels detected ({bads}), > {MAX_BAD_CHANNELS}. "
                               "Review bad_channel_detection.csv and manual decisions before proceeding.")
        if len(raw.ch_names) - len(bads) < MIN_ICA_GOOD_CHANNELS:
            raise RuntimeError(f"Too few good channels for ICA: {len(raw.ch_names) - len(bads)}")
        prep.info["bads"] = bads
        prep.set_eeg_reference("average", projection=False, verbose="ERROR")
        rank = estimate_ica_rank(prep)
        main = raw.copy().filter(*ANALYSIS_PASSBAND, verbose="ERROR")
        main.info["bads"] = bads
        main.set_eeg_reference("average", projection=False, verbose="ERROR")
        ica = ICA(n_components=rank, method="infomax",
                  fit_params={"extended": True}, random_state=RANDOM_SEED,
                  max_iter="auto")
        ica.fit(prep, picks="eeg", reject_by_annotation=True, verbose="ERROR")
        if ica.n_components_ != rank:
            raise RuntimeError(f"ICA rank mismatch: requested {rank}, fitted {ica.n_components_}")
        probs = get_iclabel_probs(prep, ica, args.iclabel_backend)
        reject_ic = sorted(i for i, pp in enumerate(probs)
                           if any(pp[IC_CLASSES.index(label)] >= ICLABEL_THRESHOLD
                                  for label in REJECT_CLASSES))
        pd.DataFrame([{**{"component": i},
                       **{f"p_{k.replace(' ', '_')}": float(p)
                          for k, p in zip(IC_CLASSES, probs[i])},
                       "predicted_class": IC_CLASSES[int(np.argmax(probs[i]))],
                       "reject_by_threshold": i in reject_ic,
                       "manual_review": "PENDING"}
                      for i in range(len(probs))]).to_csv(
                          out / "iclabel_component_probabilities.csv", index=False)
        ica.exclude = reject_ic
        ica.save(out / "decomposition-ica.fif", overwrite=True)
        try:
            save_ica_maps(ica, out)
            plotting_warning = None
        except Exception as exc:
            plotting_warning = f"ICA plots could not be generated: {exc}"
        ica.apply(main, exclude=reject_ic, verbose="ERROR")
        if bads:
            main.interpolate_bads(reset_bads=False,
                                  method={"eeg": "spline"}, verbose="ERROR")
        main.info["bads"] = []
        main.set_eeg_reference("average", projection=False, verbose="ERROR")
        if main.n_times != expected or len(main.annotations) != original_annotations_count:
            raise AssertionError("Preprocessing changed samples or event annotation count")
        if main.ch_names != selected or len(main.ch_names) != 30:
            raise AssertionError("Preprocessing changed channel identities")
        if original_annotation_descriptions != list(main.annotations.description):
            raise AssertionError("Event annotation descriptions changed")
        if not np.allclose(original_annotation_onsets, np.asarray(main.annotations.onset),
                           rtol=0, atol=1.0 / sf):
            raise AssertionError("Event times changed by more than one target sample")
        for start in range(0, main.n_times, int(60 * sf)):
            block = main.get_data(start=start, stop=min(main.n_times, start + int(60 * sf)))
            if not np.isfinite(block).all():
                raise RuntimeError(f"Non-finite EEG at sample {start}")
        main.save(target, overwrite=True, verbose="ERROR")
        pd.DataFrame([{ "channel": ch,
                        "pyprep_candidate_bad": ch in automatic,
                        "manually_bad": ch in manual_bad,
                        "manually_good": ch in manual_good,
                        "interpolated": ch in bads,
                        "original_measured": ch not in bads,
                        "pyprep_reasons": ";".join(sorted(str(k) for k, members
                                     in reasons.items() if ch in members and k != "bad_all"))}
                      for ch in selected]).to_csv(out / "channel_decisions.csv", index=False)
        metadata = {"version": VERSION, "recording": rid, "subject": subject_from_name(rid),
                    "source_set": str(path.resolve()), "original_sfreq_hz": source_sfreq,
                    "original_samples": source_samples, "original_channels": original_channels,
                    "non_scalp_removed": removed, "scalp_channels": selected,
                    "montage_source": montage_source,
                    "processed_sfreq_hz": sf, "processed_samples": expected,
                    "original_annotations": int(len(source_events)),
                    "processed_annotations": int(len(main.annotations)),
                    "analysis_filter_hz": list(ANALYSIS_PASSBAND),
                    "ica_filter_hz": list(ICA_PASSBAND), "line_frequency": chosen_line,
                    "bad_channels": bads, "n_interpolated": len(bads),
                    "pyprep_subsample": subset_description, "pyprep_ransac": False,
                    "ica_rank": rank, "ica_components": ica.n_components_,
                    "iclabel_rejected_components": reject_ic,
                    "ica_plots_warning": plotting_warning,
                    "epochs_created": 0, "samples_dropped": 0,
                    "alert_drowsy_labels_created": False, "features_extracted": False,
                    "manual_ica_review_required": True,
                    "cautions": ["ICA decisions are automated candidate decisions requiring visual QC.",
                       "Fallback electrode montage must be checked against original cap geometry.",
                       "The original EEG reference cannot be proven from channel names alone.",
                       "Original event annotations preserved; resampling changes sample indices."]}
        save_json(out / "preprocessing_metadata.json", metadata)
        save_json(marker, {"source_set": str(path.resolve()),
                           "source_size": source_stat.st_size,
                           "source_mtime_ns": source_stat.st_mtime_ns,
                           "config": run_config, "output_fif": str(target.resolve()),
                           "n_samples": expected,
                           "n_annotations": len(main.annotations),
                           "review_status": "AUTO_PREPROCESSED_MANUAL_QC_REQUIRED"})
        print(f"SUCCESS {rid}: {expected} continuous samples at {sf:g} Hz; "
              f"bad channels={len(bads)}, rejected ICs={len(reject_ic)}", flush=True)
        return {"recording": rid, "subject": subject_from_name(rid),
                "status": "success", "bad_channels": len(bads),
                "rejected_ica_components": len(reject_ic)}
    finally:
        del raw, prep, main
        gc.collect()


def self_test():
    assert subject_from_name("s01_051017m") == "S01"
    assert subject_from_name("s53_090925m") == "S53"
    assert clean_channel_label("VEHICLE POSITION") in EXCLUDE_NAMES
    assert len(IC_CLASSES) == 7
    assert TARGET_SFREQ == 250
    assert MAX_BAD_CHANNELS == 7
    assert ANALYSIS_PASSBAND[1] < TARGET_SFREQ / 2
    channels = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FT7", "FC3", "FCz",
                "FC4", "FT8", "T3", "C3", "Cz", "C4", "T4", "TP7", "CP3", "CPz",
                "CP4", "TP8", "T5", "P3", "Pz", "P4", "T6", "O1", "Oz", "O2"]
    rng = np.random.default_rng(42)
    info = mne.create_info(channels + ["VEHICLE POSITION"], 500,
                           ch_types=["eeg"] * 30 + ["misc"])
    signal = rng.normal(0, 1e-6, (31, 2000))
    synthetic = mne.io.RawArray(signal, info, verbose="ERROR")
    synthetic.set_annotations(mne.Annotations([1.0], [0.0], ["deviation_event"]))
    good_channels = choose_scalp_channels(synthetic)
    assert len(good_channels) == 30
    synthetic.pick(good_channels)
    set_montage_safely(synthetic)
    synthetic.resample(250, verbose="ERROR")
    synthetic.filter(.1, 40., verbose="ERROR")
    synthetic.set_eeg_reference("average", projection=False, verbose="ERROR")
    assert synthetic.n_times == 1000 and len(synthetic.annotations) == 1
    assert len(synthetic.ch_names) == 30
    print("SELF-TEST PASSED: 30-channel selection, montage, resampling, "
          "continuous filtering, referencing, event annotation retention.")
    print("NOTE: Full PyPREP + ICA + ICLabel needs the installed dependencies "
          "and actual EEG recordings; those were NOT tested by this self-test.")


def verify_record(source_path: Path, root: Path):
    folder = root / source_path.stem
    out_fif = folder / "cleaned_continuous_raw.fif"
    meta_path = folder / "preprocessing_metadata.json"
    marker = folder / "PREPROCESSING_COMPLETE.json"
    if not out_fif.is_file() or not meta_path.is_file() or not marker.is_file():
        raise FileNotFoundError("Missing cleaned FIF, metadata or completion marker")
    cleaned = mne.io.read_raw_fif(str(out_fif), preload=False, verbose="ERROR")
    original = mne.io.read_raw_eeglab(str(source_path), preload=False, verbose="ERROR")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    n_expected = round(original.n_times * TARGET_SFREQ / float(original.info["sfreq"]))
    same_duration_samples = abs(cleaned.n_times - n_expected) <= 1
    orig_event_descriptions = list(original.annotations.description)
    clean_event_descriptions = list(cleaned.annotations.description)
    matching_events = len(original.annotations) == len(cleaned.annotations) and (
        orig_event_descriptions == clean_event_descriptions
    )
    if matching_events:
        orig_t = np.asarray(original.annotations.onset, float)
        clean_t = np.asarray(cleaned.annotations.onset, float)
        matching_events = bool(np.allclose(orig_t, clean_t, atol=1 / TARGET_SFREQ, rtol=0))
    finite = True
    step = int(60 * cleaned.info["sfreq"])
    for start in range(0, cleaned.n_times, step):
        if not np.isfinite(cleaned.get_data(start=start, stop=min(cleaned.n_times, start + step))).all():
            finite = False
            break
    ic_files = sorted(folder.glob("ica_component_maps_*.png"))
    n_components = int(metadata.get("ica_components", 0))
    expected_batches = (n_components + 15) // 16
    required_maps = [folder / f"ica_component_maps_{b:02d}_01.png"
                     for b in range(1, expected_batches + 1)]
    maps_ok = bool(required_maps) and all(p.is_file() and p.stat().st_size > 0 for p in required_maps)
    checks = {
        "source_exists": source_path.is_file(),
        "saved_fif_exists": out_fif.is_file(),
        "saved_ica_exists": (folder / "decomposition-ica.fif").is_file(),
        "saved_channel_table_exists": (folder / "channel_decisions.csv").is_file(),
        "saved_iclabel_table_exists": (folder / "iclabel_component_probabilities.csv").is_file(),
        "sampling_rate_is_250_hz": abs(float(cleaned.info["sfreq"]) - 250.) < 1e-6,
        "has_30_scalp_channels": len(cleaned.ch_names) == 30 and all(
            x == "eeg" for x in cleaned.get_channel_types()),
        "continuous_sample_count_preserved_after_resampling": same_duration_samples,
        "original_event_descriptions_and_times_preserved": matching_events,
        "no_nonfinite_eeg_samples": finite,
        "all_ica_map_batches_created": maps_ok,
        "no_ica_plotting_error": not metadata.get("ica_plots_warning"),
        "preprocessing_completion_marker_exists": marker.is_file(),
    }
    passed = all(checks.values())
    report = {
        "recording": source_path.name,
        "verification_result": "PASS_TECHNICAL_CHECKS_MANUAL_QC_STILL_REQUIRED" if passed
                               else "REVIEW_TECHNICAL_CHECKS",
        "checks": checks,
        "original_sampling_frequency_hz": float(original.info["sfreq"]),
        "cleaned_sampling_frequency_hz": float(cleaned.info["sfreq"]),
        "original_samples": int(original.n_times),
        "cleaned_samples": int(cleaned.n_times),
        "cleaned_duration_sec": round(cleaned.n_times / cleaned.info["sfreq"], 3),
        "original_event_count": int(len(original.annotations)),
        "saved_event_count": int(len(cleaned.annotations)),
        "montage_source": metadata.get("montage_source"),
        "interpolated_channels": metadata.get("bad_channels"),
        "rejected_ica_components": metadata.get("iclabel_rejected_components"),
        "ica_components_total": n_components,
        "ica_plot_figures": [p.name for p in ic_files],
        "ica_plots_warning": metadata.get("ica_plots_warning"),
        "important_limitations": [
            "Automated technical checks cannot establish that ICA rejection is physiologically correct.",
            "A standard montage fallback needs verification against the actual electrode cap.",
            "Compare raw and cleaned EEG visually and review rejected ICA scalp maps and probabilities.",
            "No epochs or microstate features were computed.",
        ],
    }
    save_json(folder / "PREPROCESSING_VERIFICATION.json", report)
    pd.DataFrame([{"check": k, "passed": v} for k, v in checks.items()]).to_csv(
        folder / "PREPROCESSING_VERIFICATION_CHECKLIST.csv", index=False)
    failed_checks = [name for name, ok in checks.items() if not ok]
    print(f"  Verification: {sum(checks.values())}/{len(checks)} technical checks passed"
          + (f" | CHECK: {', '.join(failed_checks)}" if failed_checks else ""), flush=True)
    return passed


def find_recordings(root: Path):
    if not root.is_dir():
        raise FileNotFoundError(f"Input folder not found: {root}")
    return sorted(root.rglob("*.set"), key=lambda p: str(p).casefold())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_ROOT,
                        help="Directory containing original .set files, recursively")
    parser.add_argument("--output", type=Path, default=OUT_ROOT,
                        help="NEW, separate output folder; original 62-session result is preserved")
    parser.add_argument("--iclabel-backend", choices=("onnx", "torch", "auto"), default="onnx")
    parser.add_argument("--line-freq", choices=("auto", "50", "60", "none"), default="auto")
    parser.add_argument("--manual-bads", type=Path, default=None,
                        help="Optional CSV recording,channel,decision")
    parser.add_argument("--force", action="store_true",
                        help="Reprocess sessions already completed in selected output")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process/verify only first N sorted recordings for pilot testing")
    parser.add_argument("--verify-only", action="store_true",
                        help="Recheck existing outputs without preprocessing")
    parser.add_argument("--dry-run", action="store_true",
                        help="List the discovered original recordings without processing")
    parser.add_argument("--check-deps", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.check_deps:
        dependency_check()
        return
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output folders must be different")
    if args.output.resolve().is_relative_to(args.input.resolve()):
        parser.error("Output must not be inside the raw data directory")
    if args.manual_bads is not None and not args.manual_bads.is_file():
        parser.error(f"Manual bad-channel table missing: {args.manual_bads}")
    recordings = find_recordings(args.input)
    if not recordings:
        parser.error(f"No raw .set recordings found under: {args.input}")
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be a positive integer")
        recordings = recordings[:args.limit]
    ids = [f.stem for f in recordings]
    if len(ids) != len(set(ids)):
        parser.error("Different files have duplicate recording stems; output folders would collide")
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "recording": p.stem,
        "subject": subject_from_name(p.stem),
        "source_path": str(p.resolve()),
        "input_bytes": p.stat().st_size,
    } for p in recordings]).to_csv(args.output / "ALL_INPUT_RECORDINGS.csv", index=False)
    print(f"Found {len(recordings)} .set recording sessions from "
          f"{len({subject_from_name(p.stem) for p in recordings})} distinct participants", flush=True)
    print(f"Raw inputs: {args.input}", flush=True)
    print(f"Separate processed output: {args.output}", flush=True)
    if args.dry_run:
        for n, p in enumerate(recordings, 1):
            print(f"[{n}/{len(recordings)}] {p.name}")
        return
    if not args.verify_only:
        dependency_check()
    rows = []
    checks = []
    for n, source_path in enumerate(recordings, 1):
        print(f"\n[{n}/{len(recordings)}] {source_path.name}", flush=True)
        try:
            if args.verify_only:
                row = dict(recording=source_path.stem,
                           subject=subject_from_name(source_path.stem), status="verified_existing")
            else:
                row = process_one(source_path, args.output, args)
            passed = verify_record(source_path, args.output)
            row["technical_verification_passed"] = bool(passed)
            if not passed:
                row["status"] = "review_technical_checks"
            summary = json.loads((args.output / source_path.stem /
                                  "PREPROCESSING_VERIFICATION.json").read_text(encoding="utf-8"))
            checks.append({"recording": source_path.stem, "subject": subject_from_name(source_path.stem),
                           "verification_result": summary["verification_result"],
                           **summary["checks"]})
        except Exception as exc:
            row = {"recording": source_path.stem,
                   "subject": subject_from_name(source_path.stem),
                   "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                   "technical_verification_passed": False}
            folder = args.output / source_path.stem
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "ERROR_TRACEBACK.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"  FAILED: {row['error']}", flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(args.output / "ALL_PREPROCESSING_STATUS.csv", index=False)
        if checks:
            pd.DataFrame(checks).to_csv(args.output / "ALL_TECHNICAL_VERIFICATION.csv", index=False)
    n_passed = sum(x.get("technical_verification_passed", False) for x in rows)
    n_failed = sum(x["status"] == "failed" for x in rows)
    print(f"\nDONE: {n_passed}/{len(rows)} sessions passed all technical checks; "
          f"{n_failed} execution errors; {len(rows) - n_passed - n_failed} need technical review.", flush=True)
    print("Processing report:", args.output / "ALL_PREPROCESSING_STATUS.csv")
    print("Verification report:", args.output / "ALL_TECHNICAL_VERIFICATION.csv")
    print("NOTE: technical passes do not replace manual montage, channel and ICA QC.")
    if n_passed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
