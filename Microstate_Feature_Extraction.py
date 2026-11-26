


from __future__ import annotations

import argparse
import base64
import hashlib
import io
import zlib
import json
import math
import re
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

INPUT_ROOT = Path(r"D:\EEG_RT_Behavior\Cao2019_Preprocessed_All_ICA_Fixed")
OUTPUT_DIR = Path(r"D:\EEG_RT_Behavior\Cao2019_ALL_62_SADNet_RT_MAX10SEC_42_FEATURES_HUNGARIAN")
SEED = 42
STATES = 4
EXPECTED_SESSIONS = 62
EXPECTED_CHANNELS = 30
EXPECTED_FS = 250.
WIN_SEC = 2.
MIN_RT_SEC = 0.050                
MAX_RT_SEC = 10.0                 
GLOBAL_LOOKBACK_SEC = 90.       
ALERT_FACTOR = 1.5              
FATIGUE_FACTOR = 2.5            
GFP_MIN_DISTANCE_MS = 10.       
PEAKS_PER_SUBJECT_CLASS = 400   
KMEANS_RESTARTS = 10            
KMEANS_MAXITER = 150           
KMEANS_TOL = 1e-7             
DEFAULT_PTP_UV = 150.         
SMOOTHING_VARIANTS_MS = (0., 20., 30.)  
PRIMARY_MIN_DURATION_MS = 30.            




MILZ_SOURCE_MODELS_SHA256 = "a0a50872e8ae019b68d82ba359cc8012824353bbdfec676f11d44cbfb55dfd8d"
MILZ_SOURCE_CHLIST_SHA256 = "1d7b34a6084aa4b04ddd22312696bd625825f0e6b22436eaf5728df9148ed57d"
MILZ_SOURCE_MODELS_FILENAME = "mean_models_milz_et_al_2016(5).asc"
MILZ_SOURCE_CHLIST_FILENAME = "mean_models_milz_et_al_2016_chlist(4).asc"
MILZ_MODELS_COMPRESSED_B64 = (
    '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'
    'IJXCm2KqD+n7fX/4DIgT3sA=='
)
MILZ_CHLIST_COMPRESSED_B64 = (
    'eNodjUsOwCAIBa/yruCntduGhC0sPI2n79DkjYFR0LPp9QVD3lTnJXrfYJSGsabKEAK/c8nyAgzzlSEEPqMYiqY4VHB4dOQ/nY8emEBPumj8Fto3GKV'
    'hjAtjlHQh8FzvfNh2A4ZtlSkEPqOYiv4BPoYw4Q=='
)

MILZ_CHANNEL_ALIASES = {'T3':'T7', 'T4':'T8', 'T5':'P7', 'T6':'P8'}
MILZ_EXPECTED_ROWS = list('ABCD')  
MILZ_SOURCE_ROW_ORDER_IN_FILE = 'A_B_C_D_ASSUMED_NOT_EXPLICITLY_LABELLED_IN_ASC'


def subject_id(name: str) -> str:
    match = re.match(r"(?i)^s(\d+)(?:_|$)", name)
    if match is None:
        raise ValueError(f"Unrecognized recording ID: {name}")
    return f"S{int(match.group(1)):02d}"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, Path):
        return str(x)
    return x


def jwrite(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(data), indent=2, allow_nan=False), encoding="utf-8")


def csv_write(path, data, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(data)
    if columns is not None and df.empty:
        df = pd.DataFrame(columns=columns)
    df.to_csv(path, index=False)


def discover(root: Path, expected: int, allow_partial: bool):
    if not root.is_dir():
        raise FileNotFoundError(f"Preprocessed folder missing: {root}")
    files = sorted(root.glob('*/cleaned_continuous_raw.fif'))
    if len(files) != expected and not allow_partial:
        raise RuntimeError(f"Expected {expected} cleaned sessions but found {len(files)} in {root}. "
                           "Use --allow-partial only for a deliberate subset.")
    if not files:
        raise RuntimeError(f"No cleaned session FIF files found under {root}")
    if len({p.parent.name for p in files}) != len(files):
        raise RuntimeError("Duplicate recording IDs")
    return files


def event_code(description: str):
    
    s = str(description).strip()
    if re.fullmatch(r"0*25[1-4]", s):
        return int(s)
    
    s = re.sub(r"^(?:Stimulus|Response|Event|Marker|Trigger)\s*[/_:\-]?\s*(?:S|R)?\s*[/_:\-]?\s*",
               "", s, flags=re.I)
    return int(s) if re.fullmatch(r"0*25[1-4]", s) else None


def event_list(raw):
    fs = float(raw.info['sfreq'])
    events = []
    all_descriptions = Counter()
    for a in raw.annotations:
        desc = str(a['description'])
        all_descriptions[desc] += 1
        code = event_code(desc)
        if code is None:
            continue
        
        sec = float(a['onset']) - float(raw.first_time)
        sample = int(round(sec * fs))
        if 0 <= sample < raw.n_times:
            events.append(dict(code=code, sample=sample,
                               time_sec=sample/fs, description=desc))
    events.sort(key=lambda z: (z['sample'], {251:0,252:0,253:1,254:2}.get(z['code'],9)))
    return events, all_descriptions


EVENT_COLS = [
    'recording','subject','event_id','deviation_code','deviation_direction',
    'deviation_sample','deviation_sec','response_sample','response_sec',
    'response_offset_sample','n_responses_before_next_deviation',
    'local_rt_sec','rt_status','rt_valid',
    'n_response_offsets_before_next_deviation',
    'next_deviation_sample','response_offset_sec',
    'seconds_offset_to_next_deviation','event_sequence_integrity',
    'alert_rt_baseline_sec','alert_threshold_sec','fatigue_threshold_sec','global_rt_sec',
    'n_prior_completed_rt_in_90sec','paper_label','condition','label_status',
    'epoch_start_sample','epoch_stop_sample_exclusive','epoch_start_sec',
    'epoch_stop_sec_exclusive','max_channel_ptp_uv','eeg_selected',
    'eeg_exclusion_reason'
]
MATCH_EVENT_COLS = EVENT_COLS[:19]


def match_deviations(events, recording):
    
    events=sorted(events,key=lambda e:(e['sample'],
                  {251:0,252:0,253:1,254:2}.get(e['code'],9)))
    departures=[e for e in events if e['code'] in (251,252)]
    rows=[]
    for i,dev in enumerate(departures):
        next_sample=(departures[i+1]['sample'] if i+1<len(departures)
                     else math.inf)
        trial=[e for e in events if dev['sample']<e['sample']<next_sample
               and e['code'] in (253,254)]
        responses=[e for e in trial if e['code']==253]
        offsets=[e for e in trial if e['code']==254]
        response=responses[0] if responses else None
        offset=(offsets[0] if offsets else None)
        rt=(response['time_sec']-dev['time_sec'] if response is not None else np.nan)
        
        if not responses:
            status='missing_253_response_onset'
        elif len(responses)>1:
            status='multiple_253_response_onsets'
        elif not np.isfinite(rt) or rt<MIN_RT_SEC:
            status='reaction_time_below_50ms'
        elif not offsets:
            status='missing_254_response_offset'
        elif len(offsets)>1:
            status='multiple_254_response_offsets'
        elif not (dev['sample']<response['sample']<offset['sample']<next_sample):
            status='invalid_marker_order_251_252_253_254'
        elif rt > MAX_RT_SEC:
            status='reaction_time_above_10sec'
        else:
            status='valid'
        offset_gap=(float(next_sample-offset['sample'])/EXPECTED_FS
                    if offset is not None and np.isfinite(next_sample) else np.nan)
        rows.append(dict(
            recording=recording,subject=subject_id(recording),event_id=i+1,
            deviation_code=dev['code'],
            deviation_direction='left' if dev['code']==251 else 'right',
            deviation_sample=dev['sample'],deviation_sec=dev['time_sec'],
            response_sample=(response['sample'] if response else np.nan),
            response_sec=(response['time_sec'] if response else np.nan),
            response_offset_sample=(offset['sample'] if offset else np.nan),
            n_responses_before_next_deviation=len(responses),
            local_rt_sec=rt,rt_status=status,rt_valid=status=='valid',
            n_response_offsets_before_next_deviation=len(offsets),
            next_deviation_sample=(next_sample if np.isfinite(next_sample) else np.nan),
            response_offset_sec=(offset['time_sec'] if offset else np.nan),
            seconds_offset_to_next_deviation=offset_gap,
            
            event_sequence_integrity=('PASS' if status in ('valid','reaction_time_above_10sec') else 'FAIL'),
        ))
    return pd.DataFrame(rows,columns=MATCH_EVENT_COLS)


def strict_lt(value, threshold):
    return bool(value < threshold and not np.isclose(value, threshold, rtol=0., atol=1e-12))


def strict_gt(value, threshold):
    return bool(value > threshold and not np.isclose(value, threshold, rtol=0., atol=1e-12))


def attach_labels(df: pd.DataFrame, alert_ref: float):
    
    df = df.sort_values('deviation_sample').copy().reset_index(drop=True)
    if bool((df['rt_valid'] & (pd.to_numeric(df['local_rt_sec'],errors='coerce')>MAX_RT_SEC)).any()):
        raise AssertionError('RT >10 seconds marked valid before condition labeling')
    globals_, history_, conditions_, labels_, statuses_ = [], [], [], [], []
    for i, r in df.iterrows():
        earlier = df.iloc[:i]
        
        earlier = earlier[(earlier['rt_valid']) &
                          (earlier['deviation_sec'] >= r.deviation_sec-GLOBAL_LOOKBACK_SEC) &
                          (earlier['response_sec'] < r.deviation_sec)]
        grt = float(earlier.local_rt_sec.mean()) if len(earlier) else np.nan
        globals_.append(grt)
        history_.append(len(earlier))
        lrt = float(r.local_rt_sec)
        if not bool(r.rt_valid):
            label, cls, status = np.nan, None, str(r.rt_status)
        elif not np.isfinite(alert_ref) or alert_ref <= 0:
            label, cls, status = np.nan, None, 'no_valid_subject_alert_reference'
        elif not np.isfinite(grt):
            label, cls, status = np.nan, None, 'no_completed_valid_rt_in_previous_90sec'
        elif strict_lt(lrt, ALERT_FACTOR*alert_ref) and strict_lt(grt, ALERT_FACTOR*alert_ref):
            label, cls, status = 2, 'Alert', 'selected_optimal_as_alert'
        elif strict_gt(lrt, FATIGUE_FACTOR*alert_ref) and strict_gt(grt, FATIGUE_FACTOR*alert_ref):
            label, cls, status = 1, 'Fatigue', 'selected_poor_as_fatigue'
        else:
            label, cls, status = 0, None, 'normal_excluded_binary'
        conditions_.append(cls)
        labels_.append(label)
        statuses_.append(status)
    df['alert_rt_baseline_sec'] = alert_ref
    df['alert_threshold_sec'] = ALERT_FACTOR*alert_ref
    df['fatigue_threshold_sec'] = FATIGUE_FACTOR*alert_ref
    df['global_rt_sec'] = globals_
    df['n_prior_completed_rt_in_90sec'] = history_
    df['paper_label'] = labels_
    df['condition'] = conditions_
    df['label_status'] = statuses_
    return df


def bad_annotation_segments(raw):
    fs = float(raw.info['sfreq'])
    spans = []
    for a in raw.annotations:
        if str(a['description']).lower().startswith('bad'):
            begin = int(math.floor((float(a['onset'])-raw.first_time) * fs))
            end = int(math.ceil((float(a['onset'])-raw.first_time + float(a['duration'])) * fs))
            if end > begin:
                spans.append((begin,end))
    return spans


def epoch_intersects_bad(start, stop, intervals):
    return any(e > start and b < stop for b,e in intervals)


def validate_raw(raw, channel_names=None):
    if not np.isclose(raw.info['sfreq'], EXPECTED_FS, atol=1e-6):
        raise RuntimeError(f"Expected cleaned EEG at 250 Hz, found {raw.info['sfreq']}")
    if len(raw.ch_names) != EXPECTED_CHANNELS or any(t!='eeg' for t in raw.get_channel_types()):
        raise RuntimeError(f"Expected exactly 30 EEG scalp channels, got {raw.ch_names}")
    if raw.info['bads']:
        raise RuntimeError(f"Unresolved bad channels: {raw.info['bads']}")
    if channel_names is not None and [c.upper() for c in raw.ch_names] != [c.upper() for c in channel_names]:
        raise RuntimeError("Channels/order inconsistent across recordings; no silent reordering")
    return list(raw.ch_names)


def select_eeg_epochs(raw, labeled, ptp_uv):
    
    n = int(round(WIN_SEC*raw.info['sfreq']))
    if n != 500:
        raise RuntimeError(f'Expected 500 samples per event, obtained {n}')
    annotated_bad = bad_annotation_segments(raw)
    last_end = -1
    tab = labeled.copy()
    for col in ('epoch_start_sample','epoch_stop_sample_exclusive',
                'epoch_start_sec','epoch_stop_sec_exclusive','max_channel_ptp_uv'):
        tab[col] = np.nan
    tab['eeg_selected'] = False
    tab['eeg_exclusion_reason'] = 'not_Alert_or_Fatigue'
    for i, r in tab.iterrows():
        if r['condition'] not in ('Alert','Fatigue'):
            continue
        stop = int(r.deviation_sample)
        start = stop-n
        tab.at[i,'epoch_start_sample'] = start
        tab.at[i,'epoch_stop_sample_exclusive'] = stop
        tab.at[i,'epoch_start_sec'] = start/raw.info['sfreq']
        tab.at[i,'epoch_stop_sec_exclusive'] = stop/raw.info['sfreq']
        if start<0 or stop>raw.n_times:
            tab.at[i,'eeg_exclusion_reason'] = 'epoch_out_of_bounds'
        elif start<last_end:
            tab.at[i,'eeg_exclusion_reason'] = 'overlap_with_previous_accepted_epoch'
        elif epoch_intersects_bad(start,stop,annotated_bad):
            tab.at[i,'eeg_exclusion_reason'] = 'bad_eeg_annotation_overlap'
        else:
            data = raw.get_data(start=start,stop=stop)
            if data.shape != (EXPECTED_CHANNELS,n) or not np.isfinite(data).all():
                tab.at[i,'eeg_exclusion_reason'] = 'nonfinite_or_wrong_epoch_shape'
            else:
                peak = float(np.max(np.ptp(data,axis=1))*1e6)
                tab.at[i,'max_channel_ptp_uv'] = peak
                if ptp_uv is not None and peak>ptp_uv:
                    tab.at[i,'eeg_exclusion_reason'] = 'ptp_above_threshold'
                else:
                    tab.at[i,'eeg_exclusion_reason'] = 'accepted'
                    tab.at[i,'eeg_selected'] = True
                    last_end = stop
    return tab


def gfp(x):
    return np.std(x, axis=0, ddof=0)


def unit_maps(rows):
    x = np.asarray(rows, dtype=np.float64)
    x = x - x.mean(axis=1,keepdims=True)
    norms = np.linalg.norm(x,axis=1)
    out = np.zeros_like(x)
    np.divide(x,norms[:,None],out=out,where=norms[:,None]>1e-12)
    return out,norms


def gfp_peak_maps(epoch_uv):
    field = gfp(epoch_uv)
    min_samples = max(1,int(round(GFP_MIN_DISTANCE_MS/1000.*EXPECTED_FS)))
    indices, _ = find_peaks(field,distance=min_samples)
    indices = indices[(indices>0) & (indices<epoch_uv.shape[1]-1)]
    if not len(indices):
        return np.empty((0,epoch_uv.shape[0]),dtype=np.float64)
    maps, norms = unit_maps(epoch_uv[:,indices].T)
    return maps[norms>1e-12]


class RandomPeakSample:
    
    def __init__(self,k,seed):
        self.k=int(k)
        self.rng=np.random.default_rng(seed)
        self.values=np.empty((0,EXPECTED_CHANNELS),dtype=np.float32)
        self.keys=np.empty(0,dtype=float)
        self.candidates=0

    def add(self, maps):
        if len(maps)==0:
            return
        self.candidates += len(maps)
        keys = self.rng.random(len(maps))
        comb_keys = np.r_[self.keys, keys]
        comb_values = np.concatenate([self.values, np.asarray(maps,dtype=np.float32)],axis=0)
        if len(comb_keys)>self.k:
            keep=np.argpartition(comb_keys,self.k-1)[:self.k]
        else:
            keep=np.arange(len(comb_keys))
        self.keys=comb_keys[keep]
        self.values=comb_values[keep]


def fit_modified_kmeans(peaks, nstates=4, nrestarts=10, maxiter=150, seed=42):
    
    X,norms=unit_maps(peaks)
    X=X[norms>1e-9]
    if len(X)<5*nstates:
        raise RuntimeError(f"Only {len(X)} viable GFP peaks; need >= {5*nstates}")
    rng=np.random.default_rng(seed)
    best=-math.inf; best_centers=None; best_restart=None; best_iter=None
    for restart in range(nrestarts):
        centers=X[rng.choice(len(X),size=nstates,replace=False)].copy()
        prev=None
        for it in range(maxiter):
            label=np.argmax(np.square(X@centers.T),axis=1)
            new=np.empty_like(centers)
            for j in range(nstates):
                subset=X[label==j]
                if len(subset)<2:
                    new[j]=X[rng.integers(len(X))]
                    continue
                vals,vecs=np.linalg.eigh(subset.T@subset)
                vec=vecs[:,-1]
                if vec@centers[j]<0:vec=-vec
                vec-=vec.mean()
                new[j]=vec/(np.linalg.norm(vec)+1e-30)
            centers=new
            score=float(np.mean(np.max(np.square(X@centers.T),axis=1)))
            if prev is not None and abs(score-prev)<=KMEANS_TOL*max(1.,abs(prev)):
                break
            prev=score
        if score>best:
            best=score
            best_centers=centers.copy()
            best_restart=restart
            best_iter=it+1
    return best_centers,dict(n_training_peaks=len(X),k=nstates,
                              restarts=nrestarts,max_iterations=maxiter,
                              selected_restart=best_restart,selected_iterations=best_iter,
                              training_mean_spatial_r2=best)


def decode_embedded_milz():
    
    raw_models=zlib.decompress(base64.b64decode(MILZ_MODELS_COMPRESSED_B64))
    raw_chlist=zlib.decompress(base64.b64decode(MILZ_CHLIST_COMPRESSED_B64))
    if hashlib.sha256(raw_models).hexdigest()!=MILZ_SOURCE_MODELS_SHA256:
        raise RuntimeError('Embedded Milz numeric reference checksum FAILED')
    if hashlib.sha256(raw_chlist).hexdigest()!=MILZ_SOURCE_CHLIST_SHA256:
        raise RuntimeError('Embedded Milz channel list checksum FAILED')
    names=raw_chlist.decode('utf-8').split()
    maps=np.loadtxt(io.BytesIO(raw_models),dtype=np.float64)
    if maps.shape!=(4,61) or len(names)!=61 or len(set(n.upper() for n in names))!=61:
        raise RuntimeError(f'Expected 4x61 Milz maps and 61 unique channel names: '
                           f'found {maps.shape}, {len(names)}')
    if not np.isfinite(maps).all() or np.any(np.std(maps,axis=1)<1e-8):
        raise RuntimeError('Invalid or flat embedded Milz map')
    return maps, names


def matched_milz_reference(channels):
    
    full,ref_names=decode_embedded_milz()
    index={ch.upper():i for i,ch in enumerate(ref_names)}
    target=[str(ch).strip().upper() for ch in channels]
    if len(target)!=30 or len(set(target))!=30:
        raise RuntimeError('Milz reference needs exactly 30 unique EEG target channels')
    mapped=[MILZ_CHANNEL_ALIASES.get(ch,ch) for ch in target]
    missing=[ch for ch,m in zip(target,mapped) if m not in index]
    if missing or len(set(mapped))!=30:
        raise RuntimeError('Milz 61-to-30 mapping FAILED: missing or duplicated channels: '
                           f'{missing}; mapped={mapped}')
    raw30=full[:,[index[m] for m in mapped]]
    norm30,norm=unit_maps(raw30)
    if np.any(norm<1e-9) or not np.isfinite(norm30).all():
        raise RuntimeError('Invalid Milz 30-channel reference after renormalization')
    similarities=np.abs(norm30@norm30.T)
    np.fill_diagonal(similarities,0.)
    if similarities.max()>=0.98:
        raise RuntimeError('Reference maps are near identical after 30-channel reduction')
    rows=[dict(eeg_channel=ch,requested_upper=ch.upper(),
               reference_channel=mapped[i],reference_column_0based=int(index[mapped[i]]),
               used_legacy_alias=bool(mapped[i]!=target[i])) for i,ch in enumerate(channels)]
    return norm30,raw30,rows


def compare_previous_reference_npz(path, channels, embedded_raw30):
    
    if path is None:
        return {'external_comparison_requested':False}
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with np.load(path,allow_pickle=False) as z:
        if set(['maps','ch_names','labels'])-set(z.files):
            raise RuntimeError('Comparison NPZ lacks maps/ch_names/labels')
        oldmaps=np.asarray(z['maps'],float)
        oldnames=[str(n).upper() for n in z['ch_names']]
        labels=[str(x) for x in z['labels']]
    target=[c.upper() for c in channels]
    if labels!=list('ABCD') or oldmaps.shape!=(4,30) or len(set(oldnames))!=30 or set(oldnames)!=set(target):
        raise RuntimeError('Comparison NPZ names, shape or row labels differ')
    aligned=oldmaps[:,[oldnames.index(n) for n in target]]
    maxdiff=float(np.max(np.abs(aligned-embedded_raw30)))
    if maxdiff>1e-10:
        raise RuntimeError(f'External comparison reference differs from ORIGINAL embedded ASC by {maxdiff:.5g}; STOP')
    return dict(external_comparison_requested=True,external_comparison_file=str(Path(path).resolve()),
                maximum_absolute_input_value_difference=maxdiff,match=True)


def audit_reference(channels, out, reference_npz=None, source_models=None, source_chlist=None,
                    raw_info=None):
    
    out.mkdir(parents=True,exist_ok=True)
    reference,raw30,channel_rows=matched_milz_reference(channels)
    
    
    source_dir=out/'reference_sources'
    source_dir.mkdir(parents=True,exist_ok=True)
    (source_dir/MILZ_SOURCE_MODELS_FILENAME).write_bytes(
        zlib.decompress(base64.b64decode(MILZ_MODELS_COMPRESSED_B64)))
    (source_dir/MILZ_SOURCE_CHLIST_FILENAME).write_bytes(
        zlib.decompress(base64.b64decode(MILZ_CHLIST_COMPRESSED_B64)))
    csv_write(out/'MILZ_61_TO_30_CHANNEL_MAPPING.csv',channel_rows)
    np.savez_compressed(out/'MILZ_VERIFIED_30CH_REFERENCE.npz',
                        maps=raw30,ch_names=np.asarray(channels),labels=np.asarray(list('ABCD')),
                        normalized_maps=reference,
                        reference_row_status=np.asarray(MILZ_SOURCE_ROW_ORDER_IN_FILE))
    compare=compare_previous_reference_npz(reference_npz, channels, raw30)
    original_checks={}
    for tag,fp,sha in [('models',source_models,MILZ_SOURCE_MODELS_SHA256),
                       ('chlist',source_chlist,MILZ_SOURCE_CHLIST_SHA256)]:
        if fp is not None:
            p=Path(fp)
            if not p.is_file():
                raise FileNotFoundError(p)
            obs=hashlib.sha256(p.read_bytes()).hexdigest()
            if obs!=sha:
                raise RuntimeError(f'External {tag} ASC file differs from embedded source; STOP: {p}')
            original_checks[tag]=dict(file=str(p.resolve()),sha256=obs,exact_bytes_match=True)
    report=dict(status='PASS_NUMERICAL_SOURCE_AND_CHANNEL_MAPPING',
         reference_use='Numeric ordering of fitted maps only, not direct projection',
         labels_assumed_row_order=list('ABCD'),
         row_identity_verified_from_files=False,
         row_label_caution='Uploaded .asc data contain 4 numeric rows but NO A/B/C/D row label header. '
                           'A/B/C/D ordering follows supplied reference convention and must be independently '
                           'checked against the published topographies.',
         source_channel_count=61,source_map_count=4,target_channel_count=len(channels),
         model_source_filename=MILZ_SOURCE_MODELS_FILENAME,
         source_models_sha256=MILZ_SOURCE_MODELS_SHA256,
         channel_source_filename=MILZ_SOURCE_CHLIST_FILENAME,
         source_chlist_sha256=MILZ_SOURCE_CHLIST_SHA256,
         legacy_aliases=MILZ_CHANNEL_ALIASES,
         mapped_channels=channel_rows,
         external_source_checks=original_checks,
         optional_npz_crosscheck=compare,
         reference_template_pairwise_abs_correlations=np.abs(reference@reference.T).tolist(),
         note='Success validates numeric contents and channel mapping, NOT physiological A-D identity.')
    jwrite(out/'MILZ_REFERENCE_INTEGRITY_AND_MAPPING.json',report)
    if raw_info is not None:
        save_reference_topomaps(reference,raw_info,out)
    return reference,report


def save_reference_topomaps(reference, info, out):
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(12.8,3.5))
    clim=float(np.max(np.abs(reference)))
    for ax,label,m in zip(axes,'ABCD',reference):
        mne.viz.plot_topomap(m,info,axes=ax,show=False,contours=4,
                             cmap='RdBu_r',vlim=(-clim,clim))
        ax.set_title(f'Assumed Milz {label}')
    fig.suptitle('Milz numeric source -> 30 EEG channels | original row order assumed',fontsize=10)
    fig.tight_layout()
    fig.savefig(out/'MILZ_REFERENCE_30CH_TOPOGRAPHIES.png',dpi=210,bbox_inches='tight')
    plt.close(fig)


def reference_sort(fitted, channels, embedded_reference, out):
    
    fitted, norms = unit_maps(fitted)
    ref, ref_norms = unit_maps(embedded_reference)
    if fitted.shape != (4, 30) or ref.shape != (4, 30) or len(channels) != 30:
        raise ValueError('Expected four fitted and four reference 30-channel maps')
    if not np.isfinite(fitted).all() or not np.isfinite(ref).all() or np.any(norms < 1e-9) or np.any(ref_norms < 1e-9):
        raise ValueError('Invalid spatial maps')
    C = np.clip(np.abs(fitted @ ref.T), 0., 1.)
    rows, cols = linear_sum_assignment(-C)
    assignment = {int(c): int(r) for r, c in zip(rows, cols)}
    assert set(assignment) == set(range(4)) and len(set(assignment.values())) == 4
    ordered = np.empty_like(fitted)
    details = []
    for c in range(4):
        j = assignment[c]
        sign = 1 if fitted[j] @ ref[c] >= 0 else -1
        ordered[c] = sign * fitted[j]
        details.append(dict(map_label='ABCD'[c], fitted_cluster=j,
                            absolute_spatial_correlation=float(C[j,c]),
                            polarity_multiplier=sign))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(C, index=[f'cluster_{i}' for i in range(4)], columns=list('ABCD')).to_csv(out/'CANONICAL_ABSOLUTE_CORRELATION_MATRIX.csv', index_label='fitted_cluster')
    csv_write(out/'CANONICAL_NUMERIC_MATCH_AUDIT.csv', details)
    result = dict(status='PASS_JOINT_HUNGARIAN_ASSIGNMENT',
                  assignment_method='maximize sum of absolute Pearson spatial correlations across all four classes',
                  summed_absolute_spatial_correlation=float(C[rows,cols].sum()),
                  absolute_correlation_matrix=C.tolist(), map_fit_QC=details,
                  reference_used_for_order_only=True,
                  assumed_row_order='ABCD', row_identity_verified_from_files=False,
                  source_models_sha256=MILZ_SOURCE_MODELS_SHA256,
                  source_chlist_sha256=MILZ_SOURCE_CHLIST_SHA256)
    jwrite(out/'MILZ_REFERENCE_MATCH_QC.json', result)
    return ordered, list('ABCD'), result


def plot_fitted_vs_reference(templates,reference,channels,source_fif,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw=mne.io.read_raw_fif(str(source_fif),preload=False,verbose='ERROR')
    if raw.ch_names!=channels:
        raise RuntimeError('Channel mapping changed unexpectedly')
    fig,axes=plt.subplots(2,4,figsize=(13.0,7.0))
    clim=float(np.max(np.abs(np.r_[templates,reference])))
    for i,label in enumerate('ABCD'):
        mne.viz.plot_topomap(reference[i],raw.info,axes=axes[0,i],show=False,
                             contours=4,cmap='RdBu_r',vlim=(-clim,clim))
        axes[0,i].set_title(f'Milz reference {label} (assumed row order)',fontsize=9)
        mne.viz.plot_topomap(templates[i],raw.info,axes=axes[1,i],show=False,
                             contours=4,cmap='RdBu_r',vlim=(-clim,clim))
        axes[1,i].set_title(f'Your fitted {label}',fontsize=10)
    fig.suptitle('Milz numeric reference versus 4 fitted microstate maps | arbitrary polarity',fontsize=11)
    fig.tight_layout()
    fig.savefig(out/'MILZ_REFERENCE_VS_FITTED_TOPOGRAPHIES.png',dpi=210,bbox_inches='tight')
    plt.close(fig)


def topomap_plot(templates,labels,channels,source_fif,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw=mne.io.read_raw_fif(str(source_fif),preload=False,verbose='ERROR')
    if raw.ch_names!=channels:
        raise RuntimeError('Channel mismatch for plotting templates')
    fig,axes=plt.subplots(1,len(labels),figsize=(3.2*len(labels),3.5))
    vlim=float(np.max(np.abs(templates)))
    for ax,lbl,tmap in zip(axes,labels,templates):
        mne.viz.plot_topomap(tmap,raw.info,axes=ax,show=False,
                             contours=4,cmap='RdBu_r',vlim=(-vlim,vlim))
        ax.set_title(f'Microstate {lbl}')
    fig.suptitle('Data-fitted maps; sign arbitrary; A-D only numeric reference-sorted')
    fig.tight_layout()
    fig.savefig(out/'MICROSTATE_TEMPLATES.png',dpi=200,bbox_inches='tight')
    plt.close(fig)


def collapse(labels):
    boundaries=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,len(labels)]
    return labels[boundaries[:-1]],np.diff(boundaries)


def smooth_short_microstate_runs(labels, spatial_fit_r2, sfreq, min_duration_ms):
    
    y = np.asarray(labels, dtype=np.int8).copy()
    fit = np.asarray(spatial_fit_r2, dtype=np.float64)
    if fit.shape != (len(y), 4) or not np.isfinite(fit).all():
        raise ValueError('Expected finite 4-way topographic fit matrix')
    if not np.isfinite(min_duration_ms) or min_duration_ms < 0:
        raise ValueError('Minimum duration must be finite and non-negative')
    threshold_samples = max(1, int(np.ceil(min_duration_ms * sfreq / 1000. - 1e-12)))
    initial_states, initial_sizes = collapse(y)
    short_initial = int(np.count_nonzero(initial_sizes < threshold_samples))
    if threshold_samples <= 1:
        return y, dict(changed_samples=0, n_merges=0,
            initial_short_runs=0, remaining_short_runs=0,
            min_duration_requested_ms=float(min_duration_ms),
            min_duration_effective_ms=float(1000*threshold_samples/sfreq))
    n_merges = 0
    while True:
        bounds = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
        sizes = np.diff(bounds)
        small = np.flatnonzero(sizes < threshold_samples)
        if not small.size:
            break
        if len(sizes) == 1:
            
            if len(y) >= threshold_samples:
                raise AssertionError('Full-size episode wrongly considered short')
            break
        
        idx = int(small[np.argmin(sizes[small])])
        a, b = int(bounds[idx]), int(bounds[idx+1])
        neighbors = []
        if idx > 0:
            neighbors.append(int(y[a-1]))
        if idx + 1 < len(sizes):
            neighbors.append(int(y[b]))
        
        candidates = sorted(set(neighbors))
        scores = [float(fit[a:b, k].sum()) for k in candidates]
        winner = candidates[int(np.argmax(scores))]
        previous_run_count = len(sizes)
        y[a:b] = winner
        n_merges += 1
        new_run_count = len(collapse(y)[0])
        if new_run_count >= previous_run_count:
            raise AssertionError('Smoothing failed to merge a short run')
        if n_merges > len(labels):
            raise AssertionError('Minimum segment smoothing failed to converge')
    remaining = collapse(y)[1]
    n_remaining = int(np.count_nonzero(remaining < threshold_samples))
    if n_remaining and len(remaining) > 1:
        raise AssertionError('Unresolved short microstates after smoothing')
    return y, dict(changed_samples=int(np.count_nonzero(y != labels)),
        n_merges=n_merges, initial_short_runs=short_initial,
        remaining_short_runs=n_remaining,
        min_duration_requested_ms=float(min_duration_ms),
        min_duration_effective_ms=float(1000*threshold_samples/sfreq))


@dataclass
class MicrostateAccumulator:
    
    names: list[str]
    sf: float = EXPECTED_FS
    minimum_duration_ms: float = PRIMARY_MIN_DURATION_MS
    n_events: int = 0
    changed_samples_total: int = 0
    n_merged_short_runs: int = 0
    n_initial_short_runs: int = 0
    n_residual_short_runs: int = 0
    n_runs_under_20ms: int = 0
    n_runs_under_30ms: int = 0
    n_samples: int = 0
    n_episodes: np.ndarray = field(default_factory=lambda:np.zeros(4,np.int64))
    n_state_samples: np.ndarray = field(default_factory=lambda:np.zeros(4,np.int64))
    n_internal_episodes: np.ndarray = field(default_factory=lambda:np.zeros(4,np.int64))
    n_internal_samples: np.ndarray = field(default_factory=lambda:np.zeros(4,np.int64))
    gfp2_by_state: np.ndarray = field(default_factory=lambda:np.zeros(4,float))
    gfp_by_state: np.ndarray = field(default_factory=lambda:np.zeros(4,float))
    gev_by_state: np.ndarray = field(default_factory=lambda:np.zeros(4,float))
    gev_den: float = 0.
    transitions: np.ndarray = field(default_factory=lambda:np.zeros((4,4),np.int64))
    words3: Counter = field(default_factory=Counter)
    words4: Counter = field(default_factory=Counter)
    episodes_edge_n: int = 0
    samples_edge_n: int = 0

    def add(self, eeg_uv, templates):
        if eeg_uv.ndim!=2 or eeg_uv.shape[0]!=EXPECTED_CHANNELS:
            raise ValueError('Expected 30-channel epoch')
        n=eeg_uv.shape[1]
        if n!=500 or not np.isfinite(eeg_uv).all():
            raise ValueError('Expected finite 500-sample epoch')
        norm, mag=unit_maps(eeg_uv.T)
        if not np.any(mag>1e-9):
            raise ValueError('EEG epoch has no spatial variation')
        similarities=np.square(norm@templates.T)
        uncorrected_labels=np.argmax(similarities,axis=1).astype(np.int8)
        lab,smoothing_qc=smooth_short_microstate_runs(
            uncorrected_labels,similarities,self.sf,self.minimum_duration_ms)
        self.changed_samples_total += smoothing_qc['changed_samples']
        self.n_merged_short_runs += smoothing_qc['n_merges']
        self.n_initial_short_runs += smoothing_qc['initial_short_runs']
        self.n_residual_short_runs += smoothing_qc['remaining_short_runs']
        
        assigned_r2=similarities[np.arange(n),lab]
        energy=np.square(gfp(eeg_uv))
        peak_gfp=np.sqrt(energy)
        ep_states,sizes=collapse(lab)
        self.n_runs_under_20ms += int(np.sum(sizes < int(np.ceil(20*self.sf/1000.-1e-12))))
        self.n_runs_under_30ms += int(np.sum(sizes < int(np.ceil(30*self.sf/1000.-1e-12))))
        self.n_events+=1
        self.n_samples+=n
        self.gev_den+=float(energy.sum())
        for i in range(4):
            selection=lab==i
            self.n_state_samples[i]+=int(selection.sum())
            self.gfp2_by_state[i]+=float(energy[selection].sum())
            self.gfp_by_state[i]+=float(peak_gfp[selection].sum())
            self.gev_by_state[i]+=float(np.dot(energy[selection],assigned_r2[selection]))
            self.n_episodes[i]+=int(np.sum(ep_states==i))
        if len(ep_states)>2:
            for s,sz in zip(ep_states[1:-1],sizes[1:-1]):
                self.n_internal_episodes[int(s)]+=1
                self.n_internal_samples[int(s)]+=int(sz)
        self.episodes_edge_n+=min(2,len(ep_states))
        self.samples_edge_n+=int(sizes[0])+(int(sizes[-1]) if len(sizes)>1 else 0)
        for a,b in zip(ep_states[:-1],ep_states[1:]):
            self.transitions[int(a),int(b)]+=1
        for z in range(len(ep_states)-2):
            self.words3[tuple(map(int,ep_states[z:z+3]))]+=1
        for z in range(len(ep_states)-3):
            self.words4[tuple(map(int,ep_states[z:z+4]))]+=1
        return dict(n_microstate_runs=len(ep_states),
                    **({k:v for k,v in epoch_features42(lab,ep_states,sizes,energy,assigned_r2,self.sf,self.names).items() if not k.endswith(("_coverage_pct","_duration_ms","_occurrence_hz"))} if list(self.names)==list("ABCD") else {}),
                    temporal_smoothing_min_ms=float(self.minimum_duration_ms),
                    temporal_smoothing_effective_ms=smoothing_qc['min_duration_effective_ms'],
                    temporal_changed_samples=smoothing_qc['changed_samples'],
                    temporal_changed_pct=100*smoothing_qc['changed_samples']/n,
                    temporal_short_runs_before=smoothing_qc['initial_short_runs'],
                    temporal_short_runs_after=smoothing_qc['remaining_short_runs'],
                    temporal_n_merges=smoothing_qc['n_merges'],
                    n_runs_under_20ms=int(np.count_nonzero(sizes<int(np.ceil(20*self.sf/1000.-1e-12)))),
                    n_runs_under_30ms=int(np.count_nonzero(sizes<int(np.ceil(30*self.sf/1000.-1e-12)))),
                    max_gfp_uv=float(peak_gfp.max()),
                    eeg_epoch_duration_s=n/self.sf,
                    mean_topographic_fit_r2=float(np.mean(assigned_r2)),
                    per_event_total_gev=float(np.dot(energy,assigned_r2)/max(np.sum(energy),1e-20)),
                    **{f'Microstate_{self.names[i]}_coverage_pct':float(100*np.mean(lab==i)) for i in range(4)},
                    **{f'Microstate_{self.names[i]}_duration_ms':float(
                        1000*np.sum(sizes[ep_states==i])/(self.sf*np.sum(ep_states==i)))
                        if np.any(ep_states==i) else np.nan for i in range(4)},
                    **{f'Microstate_{self.names[i]}_occurrence_hz':float(
                        np.sum(ep_states==i)/(n/self.sf)) for i in range(4)})

    def result(self, recording, subject, condition):
        if self.n_samples==0:
            return None
        n=float(self.n_samples); seconds=n/self.sf
        total_episodes=int(np.sum(self.n_episodes))
        total_transitions=int(self.transitions.sum())
        internal_total=float(self.n_internal_samples.sum())
        result=dict(recording=recording, subject=subject, condition=condition,
                    n_selected_events=int(self.n_events), n_selected_seconds=seconds,
                    temporal_smoothing_min_ms=float(self.minimum_duration_ms),
                    temporal_smoothing_effective_ms=float(
                        1000*max(1, int(np.ceil(self.minimum_duration_ms*self.sf/1000.-1e-12)))/self.sf),
                    temporal_changed_samples=int(self.changed_samples_total),
                    temporal_changed_pct=float(100*self.changed_samples_total/self.n_samples),
                    temporal_short_runs_before=int(self.n_initial_short_runs),
                    temporal_short_runs_after=int(self.n_residual_short_runs),
                    temporal_n_merges=int(self.n_merged_short_runs),
                    n_runs_under_20ms=int(self.n_runs_under_20ms),
                    n_runs_under_30ms=int(self.n_runs_under_30ms),
                    n_unique_eeg_samples=int(self.n_samples), n_episode_runs=total_episodes,
                    n_within_event_transitions=total_transitions,
                    global_transition_rate_hz=total_transitions/seconds,
                    global_episode_rate_hz=total_episodes/seconds,
                    global_mean_episode_duration_ms=1000*seconds/total_episodes,
                    total_gev_fraction=float(self.gev_by_state.sum()/self.gev_den) if self.gev_den else np.nan,
                    n_edge_censored_episodes=self.episodes_edge_n,
                    n_edge_censored_samples=self.samples_edge_n,
                    complete_internal_duration_sec=internal_total/self.sf,
                    coverage_sum_pct=100*int(self.n_state_samples.sum())/n,
                    transition_boundary_policy='within each disjoint -2_to_0_sec event only')
        assert np.isclose(result['coverage_sum_pct'],100.,atol=1e-10)
        assert total_transitions==total_episodes-self.n_events
        for i,name in enumerate(self.names):
            k=f'Microstate_{name}'
            c=int(self.n_state_samples[i]); ep=int(self.n_episodes[i]); internal_ep=int(self.n_internal_episodes[i])
            result[k+'_coverage_pct']=float(100*c/n)
            result[k+'_duration_ms']=float(1000*c/(self.sf*ep)) if ep else np.nan
            result[k+'_occurrence_hz']=ep/seconds
            result[k+'_mmp_uv2']=float(self.gfp2_by_state[i]/c) if c else np.nan
            result[k+'_mean_gfp_uv']=float(self.gfp_by_state[i]/c) if c else np.nan
            result[k+'_gev_fraction']=float(self.gev_by_state[i]/self.gev_den) if self.gev_den else np.nan
            result[k+'_n_episodes']=ep
            result[k+'_n_samples']=c
            result[k+'_complete_duration_ms']=(1000*float(self.n_internal_samples[i])/
                                                  (self.sf*internal_ep) if internal_ep else np.nan)
            result[k+'_complete_occurrence_hz']=(internal_ep/(internal_total/self.sf)
                                                   if internal_total else np.nan)
            result[k+'_complete_coverage_pct']=(100*float(self.n_internal_samples[i])/internal_total
                                                 if internal_total else np.nan)
            if ep:
                assert np.isclose(result[k+'_coverage_pct'],
                                  result[k+'_duration_ms']*result[k+'_occurrence_hz']/10,rtol=1e-8)
        weighted_entropy=0.
        for i,source in enumerate(self.names):
            den=float(self.transitions[i].sum())
            probs=self.transitions[i]/den if den else np.full(4,np.nan)
            valid=probs[np.isfinite(probs)&(probs>0)]
            entropy=float(-np.sum(valid*np.log2(valid))) if den else np.nan
            result[f'Microstate_{source}_outgoing_transition_entropy_bits']=entropy
            if den:weighted_entropy+=den*entropy
            for j,destination in enumerate(self.names):
                result[f'T_{source}_to_{destination}_count']=int(self.transitions[i,j])
                result[f'P_{source}_to_{destination}']=float(probs[j])
        result['conditional_transition_entropy_bits']=(weighted_entropy/total_transitions
                                                        if total_transitions else np.nan)
        result['conditional_transition_entropy_normalized']=(
            weighted_entropy/total_transitions/np.log2(3.) if total_transitions else np.nan)
        for ngram,counter in ((3,self.words3),(4,self.words4)):
            den=sum(counter.values())
            result[f'word{ngram}_total']=den
            for word in product(range(4),repeat=ngram):
                if any(word[j]==word[j+1] for j in range(ngram-1)):
                    continue
                label=''.join(self.names[i] for i in word)
                result[f'word{ngram}_{label}_prob']=counter.get(word,0)/den if den else np.nan
            if den:
                ps=np.array(list(counter.values()),float)/den
                H=float(-np.dot(ps,np.log2(ps)))
                result[f'word{ngram}_shannon_entropy_bits']=H
                result[f'word{ngram}_entropy_normalized']=H/np.log2(4*3**(ngram-1))
                result[f'word{ngram}_unique_observed']=len(counter)
                result[f'word{ngram}_binary_loop_fraction']=(
                    sum(v for word,v in counter.items() if len(set(word))==2)/den)
            else:
                for prop in ('shannon_entropy_bits','entropy_normalized','binary_loop_fraction'):
                    result[f'word{ngram}_{prop}']=np.nan
                result[f'word{ngram}_unique_observed']=0
        return result


def generate_behavior_tables(files, output):
    
    raw_events={}
    all_subject_rts=defaultdict(list)
    all_subject_sessions=defaultdict(list)
    common_channels=None
    for i,path in enumerate(files,1):
        recording=path.parent.name; subj=subject_id(recording)
        raw=mne.io.read_raw_fif(str(path),preload=False,verbose='ERROR')
        names=validate_raw(raw,common_channels)
        common_channels=names if common_channels is None else common_channels
        events,frequency=event_list(raw)
        if not any(e['code'] in (251,252) for e in events) or not any(e['code']==253 for e in events):
            raise RuntimeError(f'{recording}: no recognized deviation/response event markers. '
                               'Check preprocessing original_event_annotations.csv; do not guess labels.')
        behavior=match_deviations(events,recording)
        raw_events[recording]=behavior
        all_subject_rts[subj].extend(behavior.loc[behavior.rt_valid,'local_rt_sec'].to_list())
        all_subject_sessions[subj].append(recording)
        counts=Counter(e['code'] for e in events)
        jwrite(output/'recordings'/recording/'ANNOTATION_EVENT_COUNTS.json',dict(
            all_annotations=frequency, recognized_triggers={str(k):v for k,v in counts.items()},
            n_left_251=counts[251],n_right_252=counts[252],
            n_responses_253=counts[253],n_offsets_254=counts[254],
            n_paired_rt_events=int(behavior.rt_valid.sum()),
            n_invalid_or_missing_rt=int((~behavior.rt_valid).sum())))
        print(f'[EVENT AUDIT {i}/{len(files)}] {recording}: left={counts[251]}, right={counts[252]}, '
              f'responses={counts[253]}, validRT={int(behavior.rt_valid.sum())}',flush=True)
    baselines={sub:float(np.percentile(rts,5)) if rts else np.nan
               for sub,rts in all_subject_rts.items()}
    jwrite(output/'SUBJECT_RT_BASELINES.json',{
        s:dict(n_sessions=len(all_subject_sessions[s]),n_valid_rt=len(all_subject_rts[s]),
               fifth_percentile_rt_sec=b) for s,b in baselines.items()})
    labeled={}
    for path in files:
        recording=path.parent.name
        labeled[recording]=attach_labels(raw_events[recording],baselines[subject_id(recording)])
    return labeled,common_channels,baselines


def write_all_sessions_alert_fatigue_counts(files, labeled, output):
    
    rows = []
    n_time = int(round(WIN_SEC * EXPECTED_FS))
    for path in files:
        rid = path.parent.name
        tab = labeled[rid]
        alert = tab['condition'].eq('Alert')
        fatigue = tab['condition'].eq('Fatigue')
        has_eeg_qc = 'eeg_selected' in tab.columns
        if has_eeg_qc:
            selected = tab['eeg_selected'].fillna(False).astype(bool)
            alert_eeg = int((alert & selected).sum())
            fatigue_eeg = int((fatigue & selected).sum())
            alert_time_samples = alert_eeg * n_time
            fatigue_time_samples = fatigue_eeg * n_time
            alert_duration = alert_eeg * WIN_SEC
            fatigue_duration = fatigue_eeg * WIN_SEC
            alert_rejected = int(alert.sum()) - alert_eeg
            fatigue_rejected = int(fatigue.sum()) - fatigue_eeg
        else:
            alert_eeg = fatigue_eeg = np.nan
            alert_time_samples = fatigue_time_samples = np.nan
            alert_duration = fatigue_duration = np.nan
            alert_rejected = fatigue_rejected = np.nan
        rows.append(dict(
            recording=rid,
            subject=subject_id(rid),
            input_fif=str(path),
            n_deviation_events=len(tab),
            n_valid_rt=int(tab['rt_valid'].astype(bool).sum()),
            n_invalid_or_missing_rt=int((~tab['rt_valid'].astype(bool)).sum()),
            n_rt_above_10sec_observed=(int((pd.to_numeric(tab['local_rt_sec'],errors='coerce')>MAX_RT_SEC).sum())
                                      if 'local_rt_sec' in tab else np.nan),
            n_rt_excluded_by_10sec_limit=(int((tab['rt_status']=='reaction_time_above_10sec').sum())
                                          if 'rt_status' in tab else np.nan),
            alert_behavior_events=int(alert.sum()),
            fatigue_behavior_events=int(fatigue.sum()),
            normal_excluded_events=int((tab['paper_label'] == 0).sum()),
            unlabeled_events=int(tab['paper_label'].isna().sum()),
            alert_eeg_events=alert_eeg,
            fatigue_eeg_events=fatigue_eeg,
            total_eeg_events=(alert_eeg + fatigue_eeg if has_eeg_qc else np.nan),
            alert_eeg_time_samples=alert_time_samples,
            fatigue_eeg_time_samples=fatigue_time_samples,
            total_eeg_time_samples=(alert_time_samples + fatigue_time_samples if has_eeg_qc else np.nan),
            alert_eeg_seconds=alert_duration,
            fatigue_eeg_seconds=fatigue_duration,
            alert_eeg_qc_rejected=alert_rejected,
            fatigue_eeg_qc_rejected=fatigue_rejected,
            samples_per_eeg_event=n_time,
            eeg_sampling_rate_hz=EXPECTED_FS,
            n_eeg_channels=EXPECTED_CHANNELS,
            count_status=('AFTER_EEG_QC' if has_eeg_qc else 'BEHAVIOR_ONLY_EEG_QC_NOT_RUN'),
        ))
    if len(rows) != len(files) or len({r['recording'] for r in rows}) != len(files):
        raise AssertionError('Consolidated count report has a missing/duplicate recording')
    if all(r['count_status'] == 'AFTER_EEG_QC' for r in rows):
        n_selected = sum(r['total_eeg_events'] for r in rows)
        n_selected_expected = sum(int(tab['eeg_selected'].sum()) for tab in labeled.values())
        if n_selected != n_selected_expected:
            raise AssertionError('Consolidated EEG event counts differ from original selection audit')
    filename = output / 'ALL_SESSIONS_ALERT_FATIGUE_COUNTS.csv'
    csv_write(filename, rows)
    print(f'[CLASS COUNTS] Saved {len(rows)} recordings to {filename}', flush=True)
    return rows


def prepare_epochs_and_training_peaks(files, labeled, output, ptp_uv, peaks_cap):
    
    reservoirs={}
    for path in files:
        subj=subject_id(path.parent.name)
        for cond in ('Alert','Fatigue'):
            key=(subj,cond)
            if key not in reservoirs:
                digest=int(hashlib.sha256(f'{SEED}|{subj}|{cond}'.encode()).hexdigest()[:8],16)
                reservoirs[key]=RandomPeakSample(peaks_cap,digest)
    records=[]
    complete=[]
    for i,path in enumerate(files,1):
        rid=path.parent.name; subj=subject_id(rid)
        raw=mne.io.read_raw_fif(str(path),preload=False,verbose='ERROR')
        audit=select_eeg_epochs(raw,labeled[rid],ptp_uv)
        audit['local_rt_over_10sec_observed'] = (
            pd.to_numeric(audit['local_rt_sec'],errors='coerce') > MAX_RT_SEC)
        audit['rt_excluded_due_to_10sec_cap'] = (
            audit['rt_status'] == 'reaction_time_above_10sec')
        csv_write(output/'recordings'/rid/'ALL_EVENTS_RT_AND_EEG_SELECTION.csv',audit)
        labeled[rid]=audit
        for cond in ('Alert','Fatigue'):
            selected=audit[(audit.condition==cond)&audit.eeg_selected]
            cand=audit[audit.condition==cond]
            qc=dict(recording=rid,subject=subj,condition=cond,
                    n_behaviorally_labeled=int(len(cand)),
                    n_selected_eeg_events=int(len(selected)),
                    n_eeg_qc_rejected=int(len(cand)-len(selected)),
                    n_selected_left=int((selected.deviation_code==251).sum()),
                    n_selected_right=int((selected.deviation_code==252).sum()),
                    n_ptp_rejected=int((cand.eeg_exclusion_reason=='ptp_above_threshold').sum()),
                    n_bad_annotation_rejected=int((cand.eeg_exclusion_reason=='bad_eeg_annotation_overlap').sum()),
                    n_out_of_bounds=int((cand.eeg_exclusion_reason=='epoch_out_of_bounds').sum()),
                    n_overlapping_epochs=int((cand.eeg_exclusion_reason=='overlap_with_previous_accepted_epoch').sum()))
            records.append(qc)
            for evt in selected.itertuples(index=False):
                a=int(evt.epoch_start_sample);b=int(evt.epoch_stop_sample_exclusive)
                data=raw.get_data(start=a,stop=b)*1e6
                reservoirs[(subj,cond)].add(gfp_peak_maps(data))
        complete.append(audit)
        print(f'[EEG SELECTION {i}/{len(files)}] {rid}: '
              f'Alert={int(((audit.condition=="Alert")&audit.eeg_selected).sum())}, '
              f'Fatigue={int(((audit.condition=="Fatigue")&audit.eeg_selected).sum())}',flush=True)
    all_events=pd.concat(complete,ignore_index=True)
    csv_write(output/'ALL_SESSIONS_EVENTS_AND_EXCLUSION_AUDIT.csv',all_events)
    n_over_10=int(all_events['local_rt_over_10sec_observed'].sum())
    n_excluded=int(all_events['rt_excluded_due_to_10sec_cap'].sum())
    csv_write(output/'RT_EXCLUDED_ABOVE_10_SECONDS.csv',
              all_events.loc[all_events['rt_excluded_due_to_10sec_cap']].copy())
    print(f'[MAX RT QC] Observed {n_over_10} RTs > {MAX_RT_SEC:g} s; '
          f'{n_excluded} otherwise-structurally-valid trials were EXCLUDED by the upper limit. '
          'None entered RT baselines, 90-s global RT history, class selection, or EEG feature extraction.',
          flush=True)
    csv_write(output/'RECORDING_CLASS_SELECTION_QC.csv',records)
    write_all_sessions_alert_fatigue_counts(files, labeled, output)
    peak_counts=[];peak_maps=[]
    for (sub,cond), reservoir in sorted(reservoirs.items()):
        peak_counts.append(dict(subject=sub,condition=cond,
                               n_candidate_GFP_peaks=reservoir.candidates,
                               n_training_GFP_peaks=len(reservoir.values)))
        if len(reservoir.values):
            peak_maps.append(reservoir.values)
    csv_write(output/'GFP_PEAK_TRAINING_AUDIT.csv',peak_counts)
    count_al=int(((all_events.condition=='Alert')&all_events.eeg_selected).sum())
    count_fa=int(((all_events.condition=='Fatigue')&all_events.eeg_selected).sum())
    if not count_al or not count_fa:
        jwrite(output/'ALL_SESSIONS_CLASS_AVAILABILITY.json',dict(
            status='CANNOT_FIT_TWO_CLASS_MAPS',
            alert_eeg_events=count_al,fatigue_eeg_events=count_fa,
            reason='SADNet strict RT thresholds plus EEG QC yielded zero events for one class across the selected dataset.',
            next_step='Inspect ALL_SESSIONS_EVENTS_AND_EXCLUSION_AUDIT.csv; do not relabel Normal to force balance.'))
        raise RuntimeError(f'Only Alert={count_al}, Fatigue={count_fa} events passed QC across all selected sessions. '
                           'The event audit has been saved; do not force labels. '
                           'This is not necessarily a code error.')
    if not peak_maps:
        raise RuntimeError('No usable GFP peaks after selection')
    return np.concatenate(peak_maps,axis=0),all_events



FEATURE_NAMES = ([f"Microstate_{k}_{metric}" for metric in
                  ("coverage_pct", "duration_ms", "occurrence_hz", "mmp_uv2", "gev_fraction")
                  for k in "ABCD"] + ["total_gev_fraction"] +
                 [f"P_{a}_to_{b}" for a in "ABCD" for b in "ABCD" if a != b] +
                 [f"Microstate_{k}_outgoing_transition_entropy_bits" for k in "ABCD"] +
                 ["mean_outgoing_transition_entropy_bits"] +
                 [f"sequence_{k}{k}_prob" for k in "ABCD"])
ID_COLUMNS = ["subject", "target", "condition", "event_id", "recording"]
assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 42


def epoch_features42(lab, ep_states, sizes, energy, assigned_r2, sf, names):
    
    if list(names) != list("ABCD"):
        raise ValueError("42-feature export requires A-D labels")
    n = len(lab)
    out = {}
    total_energy = float(np.sum(energy))
    trans = np.zeros((4,4), dtype=np.int64)
    np.add.at(trans, (ep_states[:-1], ep_states[1:]), 1)
    entropies = []
    for i,k in enumerate(names):
        mask = lab == i
        runs = int(np.sum(ep_states == i))
        count = int(mask.sum())
        prefix = f"Microstate_{k}_"
        out[prefix+"coverage_pct"] = 100.0*count/n
        out[prefix+"duration_ms"] = 1000.0*count/(sf*runs) if runs else np.nan
        out[prefix+"occurrence_hz"] = runs*sf/n
        out[prefix+"mmp_uv2"] = float(np.mean(energy[mask])) if count else np.nan
        out[prefix+"gev_fraction"] = float(np.dot(energy[mask],assigned_r2[mask])/total_energy) if total_energy else np.nan
        den = int(trans[i].sum())
        probs = trans[i]/den if den else np.full(4,np.nan)
        for j,b in enumerate(names):
            if i != j: out[f"P_{k}_to_{b}"] = float(probs[j])
        positive = probs[np.isfinite(probs) & (probs>0)]
        h = float(-np.sum(positive*np.log2(positive))) if den else np.nan
        out[prefix+"outgoing_transition_entropy_bits"] = h
        if den: entropies.append(h)
        out[f"sequence_{k}{k}_prob"] = float(np.mean((lab[:-1]==i)&(lab[1:]==i))) if n>1 else np.nan
    out["total_gev_fraction"] = float(np.dot(energy,assigned_r2)/total_energy) if total_energy else np.nan
    out["mean_outgoing_transition_entropy_bits"] = float(np.mean(entropies)) if entropies else np.nan
    assert set(out)==set(FEATURE_NAMES)
    assert np.isclose(sum(out[f"Microstate_{k}_coverage_pct"] for k in names),100.)
    if total_energy:
        assert np.isclose(sum(out[f"Microstate_{k}_gev_fraction"] for k in names),out["total_gev_fraction"])
    return out


def export_epoch42(rows, output, files):
    
    import shutil
    columns = ID_COLUMNS + FEATURE_NAMES
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=columns)
    else:
        df["target"] = df["condition"].map({"Alert":0,"Fatigue":1})
        assert df["target"].notna().all()
        df = df[columns]
        assert not df.duplicated(["subject","recording","event_id"]).any()
    root = output / "EPOCH_FEATURES_42"
    if root.exists(): shutil.rmtree(root)
    root.mkdir(parents=True)
    df.to_csv(root / "ALL_EPOCHS_42_FEATURES.csv",index=False)
    subjects = sorted({subject_id(p.parent.name) for p in files})
    counts=[]
    for subj in subjects:
        for cond in ("Alert","Fatigue"):
            folder = root / subj / cond
            folder.mkdir(parents=True,exist_ok=True)
            sub = df[(df.subject==subj)&(df.condition==cond)]
            sub.to_csv(folder / f"{subj}_{cond}_ALL_RECORDINGS.csv",index=False)
            for p in files:
                rid=p.parent.name
                if subject_id(rid)!=subj: continue
                rec=sub[sub.recording==rid]
                rec.to_csv(folder / f"{subj}_{rid}_{cond}.csv",index=False)
                counts.append(dict(subject=subj,recording=rid,condition=cond,n_epochs=len(rec)))
    assert sum(r["n_epochs"] for r in counts)==len(df)
    csv_write(root / "EXPORT_COUNTS.csv",counts)
    jwrite(root / "FEATURE_DEFINITIONS.json",dict(feature_columns=FEATURE_NAMES,
        id_columns=ID_COLUMNS,target_mapping={"Alert":0,"Fatigue":1},
        sequence_definition="Joint adjacent-sample pair probability after smoothing; denominator n_samples-1; not collapsed runs. This is the implemented sequence definition; confirm correspondence with the manuscript feature definition.",
        entropy_definition="Shannon bits; arithmetic mean over states with outgoing transitions; undefined values NaN",
        coverage_unit="percent 0-100",duration_unit="ms",occurrence_unit="Hz",mmp_unit="uV squared",
        template_scope="pooled all recordings; not leakage-free for LOSO classification"))


def extract_features(files,labeled,templates,names,output,minimum_duration_ms):
    
    per_recording={}
    per_subject={}
    event_rows=[]
    recording_rows=[]
    for i,path in enumerate(files,1):
        rid=path.parent.name;subj=subject_id(rid)
        raw=mne.io.read_raw_fif(str(path),preload=False,verbose='ERROR')
        audit=labeled[rid]
        for cond in ('Alert','Fatigue'):
            rec_key=(rid,cond); subj_key=(subj,cond)
            recacc=MicrostateAccumulator(names,minimum_duration_ms=minimum_duration_ms)
            if subj_key not in per_subject:
                per_subject[subj_key]=MicrostateAccumulator(names,minimum_duration_ms=minimum_duration_ms)
            subjacc=per_subject[subj_key]
            chosen=audit[(audit.condition==cond)&audit.eeg_selected]
            for evt in chosen.itertuples(index=False):
                start=int(evt.epoch_start_sample);end=int(evt.epoch_stop_sample_exclusive)
                eeg=raw.get_data(start=start,stop=end)*1e6
                event_result=recacc.add(eeg,templates)
                subjacc.add(eeg,templates)
                event_rows.append(dict(recording=rid,subject=subj,condition=cond,
                                       paper_label=2 if cond=='Alert' else 1,
                                       event_id=int(evt.event_id),
                                       deviation_code=int(evt.deviation_code),
                                       deviation_sec=float(evt.deviation_sec),
                                       response_sec=float(evt.response_sec),
                                       local_rt_sec=float(evt.local_rt_sec),
                                       global_rt_sec=float(evt.global_rt_sec),
                                       alert_rt_baseline_sec=float(evt.alert_rt_baseline_sec),
                                       epoch_start_sec=float(evt.epoch_start_sec),
                                       epoch_stop_sec_exclusive=float(evt.epoch_stop_sec_exclusive),
                                       max_channel_ptp_uv=float(evt.max_channel_ptp_uv),
                                       **event_result))
            result=recacc.result(rid,subj,cond)
            if result is not None:
                recording_rows.append(result)
                jwrite(output/'recordings'/rid/cond/'MICROSTATE_FEATURES.json',result)
                csv_write(output/'recordings'/rid/cond/'TRANSITION_COUNTS.csv',
                          [dict(source=names[a],destination=names[b],count=int(recacc.transitions[a,b]))
                           for a in range(4) for b in range(4)])
            per_recording[rec_key]=recacc
        print(f'[MICROSTATE {minimum_duration_ms:g}ms {i}/{len(files)}] {rid} done',flush=True)
    subject_rows=[]
    for (subj,cond),acc in sorted(per_subject.items()):
        result=acc.result('ALL_SESSIONS_POOLED_WITHOUT_CROSSING_EVENTS',subj,cond)
        if result is not None:
            result['n_contributing_sessions']=sum(per_recording[(p.parent.name,cond)].n_events>0
                                                  for p in files if subject_id(p.parent.name)==subj)
            subject_rows.append(result)
    export_epoch42(event_rows,output,files)
    csv_write(output/'EVENT_LEVEL_MICROSTATE_FEATURES.csv',event_rows)
    csv_write(output/'RECORDING_CLASS_MICROSTATE_FEATURES.csv',recording_rows)
    csv_write(output/'SUBJECT_CLASS_MICROSTATE_FEATURES.csv',subject_rows)
    csv_write(output/'SUBJECT_CLASS_COMPLETENESS.csv',[
        dict(subject=s,
             n_Alert_events=int(per_subject[(s,'Alert')].n_events),
             n_Fatigue_events=int(per_subject[(s,'Fatigue')].n_events),
             has_both_classes=bool(per_subject[(s,'Alert')].n_events and per_subject[(s,'Fatigue')].n_events))
        for s in sorted({subject_id(p.parent.name) for p in files})])
    return event_rows,recording_rows,subject_rows


def verify_all_session_montages(files, common_ch, first, output):
    
    audit=[]
    xyz0=np.asarray([ch['loc'][:3] for ch in first.info['chs']],float)
    if not np.isfinite(xyz0).all() or np.any(np.linalg.norm(xyz0,axis=1)<1e-9):
        raise RuntimeError('Milz reference cannot be applied with missing EEG electrode coordinates')
    for i,path in enumerate(files,1):
        r=mne.io.read_raw_fif(str(path),preload=False,verbose='ERROR')
        validate_raw(r,common_ch)
        xyz=np.asarray([ch['loc'][:3] for ch in r.info['chs']],float)
        largest=float(np.max(np.linalg.norm(xyz-xyz0,axis=1)))
        if not np.isfinite(largest) or largest>0.01:
            raise RuntimeError(f'{path.parent.name}: electrode geometry differs from the '
                               f'first EEG session by {largest*1000:.2f} mm; '
                               'manual montage review required. Features not started.')
        audit.append(dict(recording=path.parent.name,subject=subject_id(path.parent.name),
                          n_eeg_channels=len(r.ch_names),channel_names_match=True,
                          max_position_difference_mm=largest*1000,
                          geometry_consistency_status='PASS_NOT_INDEPENDENT_MONTAGE_VALIDATION'))
        print(f'[MONTAGE {i}/{len(files)}] {path.parent.name}: PASS',flush=True)
    csv_write(output/'ALL_SESSIONS_MONTAGE_REFERENCE_QC.csv',audit)
    return audit


def self_test():
    assert [event_code(x) for x in ['251','Stimulus/S 252','Response/R 253','254']]==[251,252,253,254]
    events=[dict(code=c,sample=int(round(t*250)),time_sec=t) for c,t in [
        (251,100),(253,100.4),(254,101.2),
        (252,110),(253,110.6),(254,111.4),
        (251,120),(253,121.9),(254,123.0),
        (252,130),(253,132.0),(254,133.0),
        (251,140),(253,140.04),
    ]]
    got=match_deviations(events,'s01_example')
    assert list(got.deviation_code)==[251,252,251,252,251]
    np.testing.assert_allclose(got.local_rt_sec,[.4,.6,1.9,2.,.04])
    assert list(got.rt_valid)==[True,True,True,True,False]
    labels=attach_labels(got,.4)
    assert np.isnan(labels.global_rt_sec.iloc[0])
    assert np.isclose(labels.global_rt_sec.iloc[1],.4)
    assert labels.paper_label.iloc[1]==0     
    assert labels.paper_label.iloc[3]==0     
    assert labels.condition.iloc[0] is None
    assert labels.label_status.iloc[-1]=='reaction_time_below_50ms'
    
    
    long_trial=[dict(code=c,sample=int(round(t*250)),time_sec=float(t)) for c,t in [
        (251,10),(253,630),(254,632),(252,640),(253,640.6),(254,642)]]
    long_result=match_deviations(long_trial,'s01_example')
    assert not bool(long_result.rt_valid.iloc[0])
    assert long_result.rt_status.iloc[0]=='reaction_time_above_10sec'
    assert long_result.event_sequence_integrity.iloc[0]=='PASS'
    assert np.isclose(long_result.local_rt_sec.iloc[0],620)
    assert bool(long_result.rt_valid.iloc[1])
    boundary_events=[dict(code=c,sample=int(round(t*250)),time_sec=float(t)) for c,t in [
        (251,10),(253,20),(254,21),          
        (252,30),(253,40.004),(254,41),     
        (251,50),(253,50.4),(254,50.8)]]
    boundary=match_deviations(boundary_events,'s01_example')
    assert list(boundary.rt_valid)==[True,False,True]
    assert boundary.rt_status.iloc[1]=='reaction_time_above_10sec'
    boundary_labels=attach_labels(boundary,0.5)
    assert boundary_labels.condition.iloc[1] is None
    assert np.isclose(boundary_labels.global_rt_sec.iloc[2],10.0), (
        'Global history incorrectly included the 10.004-s excluded event')
    missing_254=[dict(code=c,sample=int(t*250),time_sec=float(t)) for c,t in [
        (251,10),(253,10.4),(252,20),(253,20.6),(254,21.1)]]
    incomplete=match_deviations(missing_254,'s01_example')
    assert incomplete.rt_status.iloc[0]=='missing_254_response_offset'
    assert not bool(incomplete.rt_valid.iloc[0])
    multiple_253=[dict(code=c,sample=int(t*250),time_sec=float(t)) for c,t in [
        (252,10),(253,10.4),(253,10.5),(254,11)]]
    dup=match_deviations(multiple_253,'s01_example')
    assert dup.rt_status.iloc[0]=='multiple_253_response_onsets'
    assert not bool(dup.rt_valid.iloc[0])
    
    rng=np.random.default_rng(42)
    m,_=unit_maps(rng.normal(size=(4,30)))
    ac=MicrostateAccumulator(['K1','K2','K3','K4'])
    d1=rng.normal(0,2,(30,500))
    d2=rng.normal(0,2,(30,500))
    ac.add(d1,m);ac.add(d2,m)
    result=ac.result('test','S01','Alert')
    assert result['n_unique_eeg_samples']==1000
    assert np.isclose(result['coverage_sum_pct'],100.)
    assert result['n_within_event_transitions']==result['n_episode_runs']-2
    assert np.isclose(sum(result[f'Microstate_K{i}_gev_fraction'] for i in range(1,5)),
                      result['total_gev_fraction'])
    assert len(gfp_peak_maps(d1))>1
    
    labels0=np.r_[np.zeros(30,int),np.ones(3,int),np.zeros(40,int),
                  np.ones(80,int),np.full(347,2,int)].astype(np.int8)
    fit0=np.full((len(labels0),4),.01)
    fit0[np.arange(len(labels0)),labels0]=.7
    fit0[30:33,0]=.8
    uns,q0=smooth_short_microstate_runs(labels0,fit0,250,0)
    sm20,q20=smooth_short_microstate_runs(labels0,fit0,250,20)
    sm30,q30=smooth_short_microstate_runs(labels0,fit0,250,30)
    assert np.array_equal(uns,labels0) and q0['n_merges']==0
    assert np.all(sm20[30:33]==0) and np.all(sm30[30:33]==0)
    assert np.array_equal(sm20,sm30)
    assert q30['min_duration_effective_ms']==32.0
    assert q30['remaining_short_runs']==0
    assert (sm30.size==labels0.size and len(collapse(sm30)[0])<len(collapse(labels0)[0]))
    
    edge=np.r_[np.ones(2,int),np.zeros(498,int)].astype(np.int8)
    ef=np.tile(np.array([.8,.5,.2,.1]),(500,1))
    fixed,eq=smooth_short_microstate_runs(edge,ef,250,30)
    assert np.all(fixed==0) and eq['remaining_short_runs']==0
    
    acc_sm=MicrostateAccumulator(['K1','K2','K3','K4'],minimum_duration_ms=30.)
    acc_sm.add(d1,m)
    sm_summary=acc_sm.result('test','S01','Alert')
    assert sm_summary['temporal_short_runs_after']==0
    assert np.isclose(sm_summary['coverage_sum_pct'],100)
    assert np.isclose(sum(sm_summary[f'Microstate_K{i}_gev_fraction'] for i in range(1,5)),
                      sm_summary['total_gev_fraction'])
    toy=np.r_[np.repeat(0,100),np.repeat(1,200),np.repeat(0,200)]
    states,sizes=collapse(toy)
    np.testing.assert_array_equal(states,[0,1,0])
    np.testing.assert_array_equal(sizes,[100,200,200])
    full,source_ch=decode_embedded_milz()
    assert full.shape==(4,61) and len(source_ch)==61
    testchs=['Fp1','Fp2','F7','F3','Fz','F4','F8','FT7','FC3','FCz',
             'FC4','FT8','T3','C3','Cz','C4','T4','TP7','CP3','CPz','CP4','TP8',
             'T5','P3','Pz','P4','T6','O1','Oz','O2']
    ref,rawref,rows=matched_milz_reference(testchs)
    assert [r['reference_channel'] for r in rows if r['used_legacy_alias']]==['T7','T8','P7','P8']
    
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        fitted=ref[[2,0,3,1]] * np.array([-1,1,-1,1])[:,None]
        sorted_maps,labels,report=reference_sort(fitted,testchs,ref,Path(temp))
        assert labels==list('ABCD') and np.isclose(report['summed_absolute_spatial_correlation'],4.)
        from itertools import permutations
        random_maps,_ = unit_maps(rng.normal(size=(4,30)))
        _,_,audit = reference_sort(random_maps,testchs,ref,Path(temp))
        C = np.asarray(audit['absolute_correlation_matrix'])
        assert np.isclose(audit['summed_absolute_spatial_correlation'], max(sum(C[p[c],c] for c in range(4)) for p in permutations(range(4))))
        np.testing.assert_allclose(sorted_maps,ref,atol=1e-9)
        
    
    import tempfile as _tempfile
    with _tempfile.TemporaryDirectory() as _temp:
        sample_ids = ['s01_test', 's02_test', 's03_test']
        sample_files = [Path(_temp) / rid / 'cleaned_continuous_raw.fif' for rid in sample_ids]
        tests = {}
        for rid in sample_ids:
            tests[rid] = pd.DataFrame({'condition': ['Alert','Fatigue','Fatigue',None],
                                      'rt_valid':[True,True,True,False],
                                      'paper_label':[2.,1.,1.,np.nan],
                                      'eeg_selected':[True,True,False,False]})
        tests['s02_test']['eeg_selected'] = False
        checks = write_all_sessions_alert_fatigue_counts(sample_files, tests, Path(_temp))
        assert len(checks) == 3
        assert checks[0]['alert_eeg_events'] == 1 and checks[0]['fatigue_eeg_events'] == 1
        assert checks[0]['alert_eeg_time_samples'] == 500
        assert checks[1]['alert_eeg_events'] == 0 and checks[1]['fatigue_eeg_events'] == 0
        assert checks[2]['fatigue_eeg_seconds'] == 2.0
        tests_no_qc = {rid: df.drop(columns='eeg_selected') for rid, df in tests.items()}
        checks_labels_only = write_all_sessions_alert_fatigue_counts(sample_files, tests_no_qc, Path(_temp))
        assert np.isnan(checks_labels_only[0]['alert_eeg_events'])
    print('SELF TEST PASS: MAX 10s cutoff (>10 excluded, exactly 10 retained), global RT history, consolidated class counts, Milz hashes and maps, minimum-duration 0/20/30ms, '
          'edge-respecting short-run merging, and all microstate count/GEV identities.',flush=True)



def plot_temporal_smoothing_examples(raw_file, labeled_df, templates, out):
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw=mne.io.read_raw_fif(str(raw_file),preload=False,verbose='ERROR')
    colors=['#2387B8','#D58A25','#42A26C','#995CA7']
    for cond in ('Alert','Fatigue'):
        selected=labeled_df[(labeled_df['condition']==cond)&(labeled_df['eeg_selected'])]
        if selected.empty:
            continue
        evt=selected.iloc[0]
        a,b=int(evt['epoch_start_sample']),int(evt['epoch_stop_sample_exclusive'])
        data=raw.get_data(start=a,stop=b)*1e6
        norm,_=unit_maps(data.T)
        fit=np.square(norm@templates.T)
        raw_labels=np.argmax(fit,axis=1).astype(np.int8)
        segmented={0:raw_labels}
        for ms in (20,30):
            segmented[ms]=smooth_short_microstate_runs(raw_labels,fit,float(raw.info['sfreq']),ms)[0]
        sec=np.arange(data.shape[1])/float(raw.info['sfreq'])
        fig,axes=plt.subplots(4,1,figsize=(12,5.8),sharex=True,
                             gridspec_kw={'height_ratios':[1.8,1,1,1]})
        axes[0].plot(sec,gfp(data),lw=.75,color='#282828')
        axes[0].set_ylabel('GFP (µV)')
        axes[0].set_title(f'{cond}: first accepted 2-second pre-deviation EEG | event {int(evt.event_id)}')
        for ax,(ms,labs) in zip(axes[1:],segmented.items()):
            
            for j in range(4):
                arr=np.ma.masked_where(labs!=j,labs)
                ax.scatter(sec,arr,s=5,color=colors[j],marker='s')
            ax.step(sec,labs,where='post',lw=.4,color='black',alpha=.45)
            ax.set_ylim(-.6,3.6)
            ax.set_yticks(range(4),list('ABCD'))
            ax.set_ylabel('Raw' if ms==0 else f'{ms} ms')
        axes[-1].set_xlabel('Time within 2-second EEG event (s)')
        for ax in axes:
            ax.grid(axis='x',alpha=.2)
        fig.tight_layout()
        fig.savefig(out/f'SMOOTHING_LABEL_SEQUENCE_EXAMPLE_{cond.upper()}.png',
                    dpi=190,bbox_inches='tight')
        plt.close(fig)


def plot_temporal_smoothing_summary(comparison, out):
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.DataFrame(comparison)
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.7))
    for cond,group in df.groupby('condition'):
        group=group.sort_values('minimum_duration_ms')
        x=group['minimum_duration_ms'].to_numpy(float)
        for ax,key,label in zip(axes,
              ['global_mean_duration_ms','global_transition_rate_hz','GEV_pct'],
              ['Mean episode duration (ms)','Transitions per second','Total GEV (%)']):
            ax.plot(x,group[key],marker='o',label=cond)
            ax.set_ylabel(label)
            ax.set_xticks([0,20,30])
            ax.set_xlabel('Minimum duration setting (ms)')
            ax.grid(alpha=.25)
    axes[0].legend()
    fig.suptitle('All recordings: methodological sensitivity, NOT statistical comparison')
    fig.tight_layout()
    fig.savefig(out/'TEMPORAL_SMOOTHING_COMPARISON.png',dpi=190,bbox_inches='tight')
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--input-root',type=Path,default=INPUT_ROOT, help='Root folder containing all session folders with cleaned_continuous_raw.fif.')
    ap.add_argument('--allow-partial',action='store_true', help='Allow deliberate subsets; default requires exactly 62 recordings.')
    ap.add_argument('--output',type=Path,default=OUTPUT_DIR)
    ap.add_argument('--reference-npz',type=Path,default=None,
                    help='Optional OLD 30ch reference NPZ to compare byte-exact numeric maps; NOT required.')
    ap.add_argument('--source-models',type=Path,default=None,
                    help='Optional original Milz numeric ASC file to verify its SHA256 matches embedded source.')
    ap.add_argument('--source-chlist',type=Path,default=None,
                    help='Optional original Milz channel-list ASC to verify its SHA256 matches embedded source.')
    ap.add_argument('--audit-reference',action='store_true',
                    help='Verify reference SHA256, all recording channels and montage, save reference images; NO feature extraction.')
    ap.add_argument('--ptp-uv',default=str(DEFAULT_PTP_UV),
                    help='2-sec EEG epoch PTP QC in microvolts (V25, not SADNet); use none to disable.')
    ap.add_argument('--peaks-per-subject-class',type=int,default=PEAKS_PER_SUBJECT_CLASS)
    ap.add_argument('--kmeans-restarts',type=int,default=KMEANS_RESTARTS)
    ap.add_argument('--labels-only',action='store_true',help='Audit exact RT labels and sessions; NO microstate templates/features.')
    ap.add_argument('--primary-min-ms',type=int,choices=[0,20,30],default=30,
                    help='Primary output smoothing duration; all 0/20/30ms variants always computed.')
    ap.add_argument('--self-test',action='store_true',help='Run synthetic checks without accessing your data.')
    args=ap.parse_args()
    if args.self_test:
        self_test()
        return
    if (args.peaks_per_subject_class, args.kmeans_restarts, args.primary_min_ms) != (400, 10, 30):
        raise ValueError('Manuscript settings require 400 peaks, 10 initializations and primary 30 ms smoothing')
    ptp_uv=None if str(args.ptp_uv).lower()=='none' else float(args.ptp_uv)
    if ptp_uv is not None and (not np.isfinite(ptp_uv) or ptp_uv<=0):
        raise ValueError('--ptp-uv must be a positive threshold or none')
    if args.reference_npz is not None and not args.reference_npz.is_file():
        raise FileNotFoundError(args.reference_npz)
    if not args.input_root.is_dir():
        raise FileNotFoundError(f'Input root folder not found: {args.input_root}')
    if args.output.resolve() == args.input_root.resolve() or args.input_root.resolve() in args.output.resolve().parents:
        raise ValueError('Output must be separate from the input root to avoid mixing with cleaned EEG data')
    files = discover(args.input_root, EXPECTED_SESSIONS, args.allow_partial)
    print(f'ALL-SESSION ANALYSIS: discovered {len(files)} cleaned EEG recordings in {args.input_root}',flush=True)
    print('RT baseline is calculated per participant across ALL of their discovered sessions.',flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    
    first=mne.io.read_raw_fif(str(files[0]),preload=False,verbose='ERROR')
    common_ch=validate_raw(first)
    embedded_ref,reference_report=audit_reference(
        common_ch,args.output,reference_npz=args.reference_npz,
        source_models=args.source_models,source_chlist=args.source_chlist,
        raw_info=first.info)
    montage_rows=verify_all_session_montages(files,common_ch,first,args.output)
    if args.audit_reference:
        jwrite(args.output/'REFERENCE_AUDIT_FINISHED.json',dict(
             status='PASS_REFERENCE_SHA_AND_30CH_MAPPING_AND_SESSION_POSITIONS',
             n_sessions=len(files),n_subjects=len(set(x['subject'] for x in montage_rows)),
             row_label_identity_claimed=False,
             reminder='Compare reference topographies to published A-D patterns; the .asc rows have no labels.'))
        print('REFERENCE AUDIT PASS: source hashes, all channels and positions. '
              'Inspect MILZ_REFERENCE_30CH_TOPOGRAPHIES.png visually.',flush=True)
        return
    if not args.labels_only:
        old_marker=args.output/'FEATURE_EXTRACTION_FINISHED.json'
        if old_marker.is_file():
            old_marker.unlink()  
    metadata=dict(n_input_recordings=len(files),n_participants=len({subject_id(p.parent.name) for p in files}),
        source='Cao et al. 2019; SADNet Lai et al. 2024; source-named Milz et al. 2016 maps',
        Milz_reference='embedded original 4x61 ASC, reduced by verified 61-to-30 channel name aliases',
        Milz_source_sha256=MILZ_SOURCE_MODELS_SHA256,
        Milz_channel_source_sha256=MILZ_SOURCE_CHLIST_SHA256,
        Milz_reference_row_order_assumed_ABCD=True,
        Milz_reference_labels_independently_confirmed=False,
        Milz_reference_is_only_for_sorting_data_fitted_microstates=True,
        canonical_assignment="Joint 4x4 Hungarian maximization of absolute Pearson correlations",
        input_root=str(args.input_root),output_root=str(args.output),
        test_scope='ALL_62_SESSIONS' if len(files) == EXPECTED_SESSIONS else 'PARTIAL_DATASET_DELIBERATELY_ALLOWED',
        RT_reference_scope='participant pooled valid RTs across discovered sessions; GRT remains within each recording',
        final_templates_generalizable=False,
        event_codes=dict(left_deviation=251,right_deviation=252,response_onset=253,response_offset=254),
        RT_valid_lower_bound_sec=MIN_RT_SEC,RT_global_window_previous_sec=GLOBAL_LOOKBACK_SEC,
        RT_reference='fifth percentile of valid RTs pooled across ALL available sessions of each participant',
        RT_maximum_allowed_sec=MAX_RT_SEC,
        RT_maximum_policy='Study-specific exclusion: >10.0s excluded, exactly 10.0s allowed; applied BEFORE participant baseline and session 90-s global RT. Not a published SADNet/Cao maximum.',
        ordered_marker_sequence_required='251/252 -> exactly one 253 -> exactly one 254, before next deviation',
        marker_sequence_requirement_is_extra_QC_not_published_SADNet_threshold=True,
        alert_criteria='LRT < 1.5*alertRT AND preceding90sGRT < 1.5*alertRT',
        fatigue_criteria='LRT > 2.5*alertRT AND preceding90sGRT > 2.5*alertRT',
        excluded_condition='Normal (paper label 0), missing history, invalid/missing RT, or local RT >10 seconds',
        eeg_event_codes='251 and 252 both deviation ONSETS; Cao 2019 corrects SADNet 252 misdescription',
        eeg_window='[-2.0,0) seconds BEFORE deviation onset, exactly 500 samples at 250Hz',
        eeg_window_anchor_caveat='SADNet methods inconsistent: before offset vs before occurrence; pre-onset chosen to avoid leakage',
        epoch_ptp_uv=ptp_uv,ptp_threshold_origin='V25 microstate QC; NOT SADNet' if ptp_uv is not None else 'disabled',
        bad_annotation_epoch_exclusion=True,
        microstates='4 state modified K-means on pooled balanced GFP peaks; V25 methodology, NOT SADNet',
        gfp_min_distance_ms=GFP_MIN_DISTANCE_MS,
        max_training_peaks_per_subject_class=args.peaks_per_subject_class,
        kmeans_restarts=args.kmeans_restarts,kmeans_maxiter=KMEANS_MAXITER,random_seed=SEED,
        n_segments_per_event=1,event_window_overlap='not allowed',
        transitions_across_event_boundaries='NEVER',
        subject_aggregation='all sessions of each participant; no transitions across separate events',
        participant_inclusion='all discovered sessions; no unreported SADNet class-imbalance cutoff',
        inference_or_statistics_performed=False,model_training_performed=False,
        preprocessed_fif_modified=False,
        smoothing_variants_ms=list(SMOOTHING_VARIANTS_MS),
        primary_smoothing_requested_ms=float(args.primary_min_ms),
        smoothing_method='iteratively merge shortest too-short episode to best fitting IMMEDIATE neighbor using summed squared spatial correlation; independent within each 2s trial',
        smoothing_effective_30ms_at_250Hz='8 samples = 32 ms; ceil(7.5)',
        smoothing_effective_20ms_at_250Hz='5 samples = 20 ms',
        smoothing_is_part_of_SADNet=False,
        additional_eeg_filtering=False,
        preprocessed_analysis_passband_hz='0.1-40 Hz, inherited from input; no additional filtering',
        local_RT_upper_exclusion_seconds=MAX_RT_SEC,
        extreme_RT_filtering=True,
        maximum_RT_origin='Analyst-selected 10-s upper bound; NOT published SADNet/Cao criterion',
        RT_valid_requires_complete_trial=True,
        warning='Minimum-duration smoothing does not guarantee physiological microstate durations. Inspect event counts, GEV change, and reference assignment.' )
    jwrite(args.output/'METHODS_AND_THRESHOLDS.json',metadata)
    labeled,channels,baselines=generate_behavior_tables(files,args.output)
    print(f'RT labels assigned across {len(files)} recordings, {len(baselines)} participants.',flush=True)
    rt_qc = pd.concat([t[['recording','subject','rt_status','rt_valid','local_rt_sec',
                          'event_sequence_integrity']].copy() for t in labeled.values()],ignore_index=True)
    csv_write(args.output/'RT_MARKER_SEQUENCE_QC_COUNTS.csv',
              rt_qc.groupby(['rt_status','rt_valid'],dropna=False).size()
              .reset_index(name='n_deviation_events'))
    print('[RT VALIDITY / STRUCTURE QC]', rt_qc.rt_status.value_counts().to_dict(),flush=True)
    csv_write(args.output/'RT_EXCLUDED_ABOVE_10_SECONDS.csv',
              pd.concat([t.loc[t.rt_status=='reaction_time_above_10sec'].copy()
                         for t in labeled.values()],ignore_index=True))
    if args.labels_only:
        records=[]
        for path in files:
            rid=path.parent.name
            tab=labeled[rid]
            csv_write(args.output/'recordings'/rid/'RT_LABELS_ONLY.csv',tab)
            records.append(dict(recording=rid,subject=subject_id(rid),
                                n_alert=int((tab.condition=='Alert').sum()),
                                n_fatigue=int((tab.condition=='Fatigue').sum()),
                                n_normal=int((tab.paper_label==0).sum()),
                                n_unlabeled=int(tab.paper_label.isna().sum())))
        csv_write(args.output/'RT_LABELS_ONLY_ALL_SESSIONS.csv',records)
        write_all_sessions_alert_fatigue_counts(files, labeled, args.output)
        print('LABELS ONLY completed. No EEG-QC event counts or microstate feature extraction attempted.',flush=True)
        return
    peaks,all_events=prepare_epochs_and_training_peaks(files,labeled,args.output,ptp_uv,
                                                         args.peaks_per_subject_class)
    print(f'Fitting FOUR pooled modified K-means maps from {len(peaks)} balanced GFP peaks...',flush=True)
    templates,fit=fit_modified_kmeans(peaks,nstates=4,nrestarts=args.kmeans_restarts,
                                      maxiter=KMEANS_MAXITER,seed=SEED)
    if [x.upper() for x in channels]!=[x.upper() for x in common_ch]:
        raise RuntimeError('Behavior stage returned different EEG channel order than reference audit')
    templates,names,reference=reference_sort(
        templates,channels,embedded_ref,args.output)
    np.savez_compressed(args.output/'FOUR_FITTED_MICROSTATE_TEMPLATES.npz',
                        maps=templates,ch_names=np.array(channels),labels=np.array(names))
    jwrite(args.output/'MICROSTATE_TEMPLATE_FIT_QC.json',dict(**fit,reference=reference))
    try:
        plot_fitted_vs_reference(templates,embedded_ref,channels,files[0],args.output)
    except Exception as exc:
        jwrite(args.output/'MILZ_VS_FITTED_PLOT_WARNING.json',dict(error=str(exc)))
        print(f'WARNING: fitted-vs-reference plot unavailable: {exc}',flush=True)
    try:
        topomap_plot(templates,names,channels,files[0],args.output)
    except Exception as exc:
        jwrite(args.output/'MICROSTATE_TEMPLATE_PLOT_WARNING.json',dict(error=str(exc)))
        print(f'WARNING: topomap figure failed, but maps saved: {exc}',flush=True)
    
    
    import shutil
    variant_results={}
    comparison=[]
    for threshold in SMOOTHING_VARIANTS_MS:
        variant_name='unsmoothed_0ms' if threshold==0 else f'min_{int(threshold)}ms'
        variant_dir=args.output/'smoothing_variants'/variant_name
        print(f'PROCESSING {variant_name}: {"winner-take-all" if threshold==0 else "minimum-duration reassignment"}',flush=True)
        ev_rows,rec_rows,sub_rows=extract_features(
            files,labeled,templates,names,variant_dir,threshold)
        variant_results[int(threshold)]=(variant_dir,ev_rows,rec_rows,sub_rows)
        for row in rec_rows:
            comparison.append({
                'smoothing_variant':variant_name,'minimum_duration_ms':threshold,
                'recording':row['recording'],'condition':row['condition'],
                'n_events':row['n_selected_events'],
                'n_episodes':row['n_episode_runs'],
                'global_mean_duration_ms':row['global_mean_episode_duration_ms'],
                'global_transition_rate_hz':row['global_transition_rate_hz'],
                'GEV_pct':100*row['total_gev_fraction'],
                'changed_samples_pct':row['temporal_changed_pct'],
                'short_runs_before':row['temporal_short_runs_before'],
                'short_runs_after':row['temporal_short_runs_after'],
                'runs_under_20ms_after':row['n_runs_under_20ms'],
                'runs_under_30ms_after':row['n_runs_under_30ms'],
                **{f'{k}_duration_ms':row[f'Microstate_{k}_duration_ms'] for k in 'ABCD'},
                **{f'{k}_coverage_pct':row[f'Microstate_{k}_coverage_pct'] for k in 'ABCD'},
            })
    csv_write(args.output/'TEMPORAL_SMOOTHING_COMPARISON.csv',comparison)
    try:
        plot_temporal_smoothing_summary(comparison,args.output)
        
        for cond in ('Alert', 'Fatigue'):
            candidate = next((p for p in files if bool(((labeled[p.parent.name]['condition']==cond) &
                                labeled[p.parent.name]['eeg_selected']).any())), None)
            if candidate is not None:
                plot_temporal_smoothing_examples(candidate,labeled[candidate.parent.name],templates,args.output)
    except Exception as exc:
        jwrite(args.output/'TEMPORAL_SMOOTHING_PLOT_WARNING.json',dict(error=str(exc)))
        print(f'WARNING: smoothing illustrations unavailable: {exc}',flush=True)
    primary_dir,event_results,recording_results,subject_results=variant_results[int(args.primary_min_ms)]
    for filename in ('EVENT_LEVEL_MICROSTATE_FEATURES.csv',
                     'RECORDING_CLASS_MICROSTATE_FEATURES.csv',
                     'SUBJECT_CLASS_MICROSTATE_FEATURES.csv',
                     'SUBJECT_CLASS_COMPLETENESS.csv'):
        shutil.copyfile(primary_dir/filename,args.output/filename)
    if (args.output/'EPOCH_FEATURES_42').exists():
        shutil.rmtree(args.output/'EPOCH_FEATURES_42')
    shutil.copytree(primary_dir/'EPOCH_FEATURES_42',args.output/'EPOCH_FEATURES_42',dirs_exist_ok=True)
    
    counts=[(len(ev),len(rec),len(sub)) for _,ev,rec,sub in variant_results.values()]
    assert len(set(counts))==1, f'Smoothing altered selected trial counts: {counts}'
    status=dict(status='ALL_SESSIONS_MICROSTATE_FEATURE_EXTRACTION_COMPLETE_NO_STATISTICS',
                sessions=len(files),subjects=len(baselines),
                behavioral_alert_events=int((all_events.condition=='Alert').sum()),
                behavioral_fatigue_events=int((all_events.condition=='Fatigue').sum()),
                normal_events_excluded=int((all_events.paper_label==0).sum()),
                eeg_events_accepted=int(all_events.eeg_selected.sum()),
                n_event_feature_rows=len(event_results),
                n_recording_class_feature_rows=len(recording_results),
                n_subject_class_feature_rows=len(subject_results),
                n_subjects_with_both_classes=len(set(r['subject'] for r in subject_results
                                                     if r['condition']=='Alert') &
                                                 set(r['subject'] for r in subject_results
                                                     if r['condition']=='Fatigue')))
    status['epoch_feature_count'] = 42
    status['epoch_feature_folder'] = str(args.output/'EPOCH_FEATURES_42')
    status['primary_min_duration_ms'] = args.primary_min_ms
    status['all_variants_ms'] = list(SMOOTHING_VARIANTS_MS)
    status['primary_outputs_at_root'] = True
    status['all_smoothing_variant_outputs'] = str(args.output/'smoothing_variants')
    status['minimum_duration_30ms_effective_at_250Hz_ms'] = 32
    status['min_duration_applied_separately_within_each_2sec_event'] = True
    status['RT_maximum_allowed_sec'] = MAX_RT_SEC
    status['RT_maximum_exclusion_is_user_defined_not_SADNet'] = True
    status['RT_over_10sec_observed'] = int(all_events['local_rt_over_10sec_observed'].sum())
    status['RT_excluded_due_to_10sec_cap'] = int(all_events['rt_excluded_due_to_10sec_cap'].sum())
    status['RT_exactly_10sec_remains_valid'] = True
    status['complete_251_252_253_254_marker_sequence_required'] = True
    status['n_incomplete_or_malformed_trial_sequences'] = int(
        (~all_events.rt_status.isin(['valid','reaction_time_above_10sec'])).sum())
    status['single_recording_test_only'] = False
    status['baseline_not_final_all_session_subject_reference'] = False
    status['recording_alert_fatigue_counts_csv'] = 'ALL_SESSIONS_ALERT_FATIGUE_COUNTS.csv'
    status['expected_recordings'] = EXPECTED_SESSIONS
    status['discovered_recordings'] = len(files)
    status['reference_numerically_verified'] = True
    status['reference_source_row_identity_verified'] = False
    status['reference_match_qc_status'] = reference['status']
    status['manual_montage_and_ica_qc_remains_required'] = True
    jwrite(args.output/'FEATURE_EXTRACTION_FINISHED.json',status)
    print('DONE:',json.dumps(status,indent=2),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
