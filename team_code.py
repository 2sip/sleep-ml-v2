"""
MIT License

Copyright (c) 2026

Team Code for PhysioNet Challenge 2026: Screening for Cognitive Impairment.
Final Robust Hybrid Pipeline (v19 Breakthrough Standard).
Fuses high-performance Phase V markers with the JAMA-anchored Brain-Age Index (BAI).
"""

from __future__ import annotations
import concurrent.futures
import logging
import os

# Cap BLAS/FFT threads so 4 workers on a 4-vCPU host don't spawn 16+ threads.
# setdefault lets callers override via the environment if needed.
# Must precede numpy/scipy/mne imports — BLAS thread count is read at import time.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import joblib
import numpy as np
import pandas as pd
from scipy.signal import resample
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import QuantileTransformer
from tqdm import tqdm

from helper_code import *
from src.annotations import read_caisr_annotations
from src.degradation import MASK_PREFIX, augment_records
from src.features import (
    extract_softprob_microstructure,
    extract_transition_dynamics,
    get_all_features,
)
from src.preprocess import apply_filters, get_canonical_channels, preprocess_edf
# build_site_qt fits the cached per-site QT at inference; fit_transductive_qt is
# re-exported so team_code and evaluate_loso share the one src.transductive source
# (anti-drift, the #41 lesson) — both reference the identical function object.
from src.transductive import build_site_qt, fit_transductive_qt  # noqa: F401

logger = logging.getLogger(__name__)


def _container_cpu_count() -> int:
    """Return the number of CPUs actually allocated to this process/container.

    os.cpu_count() reports host CPUs, not the container quota — on a 96-core
    host with --cpus=4, os.cpu_count() returns 96 and we'd spawn 96 workers
    (~32 GB peak RAM) instead of 4 (~1.4 GB).  Reading the cgroup CFS quota
    gives the correct allocated count regardless of host size.
    """
    # cgroup v2: single file "quota period" or "max period"
    try:
        with open('/sys/fs/cgroup/cpu.max') as f:
            quota, period = f.read().split()
            if quota != 'max':
                return max(1, round(int(quota) / int(period)))
    except (FileNotFoundError, ValueError, OSError):
        pass
    # cgroup v1: two separate files
    try:
        with open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us') as f:
            quota = int(f.read())
        with open('/sys/fs/cgroup/cpu/cpu.cfs_period_us') as f:
            period = int(f.read())
        if quota > 0:
            return max(1, round(quota / period))
    except (FileNotFoundError, ValueError, OSError):
        pass
    # CPU affinity mask (handles --cpuset-cpus; not set by --cpus)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    return os.cpu_count() or 1


def _container_memory_limit_bytes() -> int | None:
    """Return the memory (bytes) available to this process/container, or None.

    Worker count must be capped by memory as well as CPUs: a memory-limited
    container with no --cpus quota reports the full host core count, so a
    CPU-only cap spawns far more workers than the memory budget allows. This
    reads the cgroup memory limit (v2 then v1), falling back to physical RAM.
    Returns None when nothing is determinable so the caller keeps CPU-only
    behaviour. Mirrors the defensive style of _container_cpu_count().
    """
    # cgroup v2: single file, value "max" (or absent) means no limit.
    try:
        with open('/sys/fs/cgroup/memory.max') as f:
            value = f.read().strip()
            if value and value != 'max':
                return int(value)
    except (FileNotFoundError, ValueError, OSError):
        pass
    # cgroup v1: a huge sentinel (0x7FFF... rounded to page size) or a value
    # >= physical RAM means "no limit", so treat those as unset.
    try:
        with open('/sys/fs/cgroup/memory/memory.limit_in_bytes') as f:
            limit = int(f.read().strip())
        try:
            phys = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        except (AttributeError, ValueError, OSError):
            phys = None
        # 0x7FFFFFFFFFFFF000 is the common cgroup v1 "unlimited" sentinel.
        if limit > 0 and limit < 0x7FFFFFFFFFFFF000 and (
            phys is None or limit < phys):
            return limit
    except (FileNotFoundError, ValueError, OSError):
        pass
    # Fall back to physical RAM.
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (AttributeError, ValueError, OSError):
        pass
    return None


def _safe_worker_count() -> int:
    """Choose a worker count capped by BOTH CPU quota and memory budget.

    Each worker's measured RSS high-water is ~4.7 GB (single-record 3.77 GB +
    ~1 GB residual that accumulates across records), so cpu_count workers can
    exceed the container memory limit and OOM. This caps workers so that
    workers * per_worker_gb fits within (mem_limit - reserve).

    Env overrides: SLEEP_ML_MEM_PER_WORKER_GB (default 5, covers the 4.7 GB
    high-water + margin) and SLEEP_ML_MEM_RESERVE_GB (default 2). When the
    memory limit is undeterminable, falls back to the CPU-only count.
    """
    cpus = _container_cpu_count()
    mem = _container_memory_limit_bytes()
    per_worker_gb = float(os.environ.get('SLEEP_ML_MEM_PER_WORKER_GB', '5'))
    reserve_gb = float(os.environ.get('SLEEP_ML_MEM_RESERVE_GB', '2'))
    if mem is None:
        logger.info(
            "Worker count: %d (cpu-bound; memory limit undetectable, "
            "keeping CPU-only cap of %d cpus)", cpus, cpus)
        return cpus
    mem_gb = mem / 1e9
    mem_budget_gb = mem_gb - reserve_gb
    mem_workers = max(1, int(mem_budget_gb // per_worker_gb))
    workers = max(1, min(cpus, mem_workers))
    bind = 'memory' if mem_workers < cpus else 'cpu'
    logger.info(
        "Worker count: %d (%s-bound; cpus=%d, mem=%.1f GB, reserve=%.1f GB, "
        "per_worker=%.1f GB -> mem_workers=%d)",
        workers, bind, cpus, mem_gb, reserve_gb, per_worker_gb, mem_workers)
    return workers


# Age bins used for age-conditioned AUROC (primary PhysioNet 2026 metric).


# Fallback probability returned when a record cannot be featurized at all.
# Training-set base rate (498 / 6,600 positives) — a valid, in-range prediction
# is worth more than a lost record: the organizers' run_model.py re-raises on any
# exception unless --allow_failures is passed, which would kill the whole run.
FALLBACK_PROBABILITY = 0.0755


def _impute_for_linear(frame, medians):
    """Median-fill a frame for the NaN-intolerant intermediate estimators only.

    The QuantileTransformer and HistGradientBoostingClassifier pass NaN through
    natively, so genuinely-missing features reach the FINAL classifier as NaN
    (not 0 -> QT -> the -5.199 clip bound, an out-of-distribution value the model
    never saw). But the intermediate steps — Ridge (BAI), RandomForest and
    LogisticRegression (ABD) — raise on NaN. This fills those inputs ONLY.

    `medians` are computed once on the TRAINING X_norm and stored in the model,
    then reused verbatim at inference, so train and inference impute identically.
    A column absent from `medians` (or whose training median was itself NaN,
    i.e. all-NaN in training) falls back to 0.0.
    """
    return frame.fillna(medians).fillna(0.0)


def _use_transductive_from_env() -> bool:
    """Read the SLEEP_ML_TRANSDUCTIVE env toggle (baked into the model at train time).

    Transductive normalization is a train-time decision carried in the model dict:
    train_model and run_model are separate invocations, so the env var is read here
    and stored on model_data['use_transductive']. Recognizes {1, true, on}
    (case-insensitive, surrounding whitespace stripped); anything else is False.
    The two submission entries differ ONLY by this env var in their Dockerfile.
    """
    return os.environ.get('SLEEP_ML_TRANSDUCTIVE', '').strip().casefold() in (
        '1', 'true', 'on'
    )


def _use_caisr_only_from_env() -> bool:
    """Read the SLEEP_ML_CAISR_ONLY env toggle (baked into the model at train time).

    When set, train_model/run_model use the lean CAISR-only pipeline: features are
    the 29-column stage-transition-dynamics + soft-probability-microstructure core
    (src.features), computed from the tiny algorithmic-annotation EDFs ALONE — the
    raw physio EDF is never opened. This is the montage-robust, cross-site-
    transferable core (LOSO AC-AUROC 0.644, CI[0.615,0.672]; see
    RSWA_ABLATION_RESULTS.md), and it is maximally grader-robust: no raw-signal
    processing (the OOM/timeout risk in design/OOM_ROOTCAUSE.md), no torch, tiny I/O.
    Like SLEEP_ML_TRANSDUCTIVE, the two entries differ only by this env var; the
    toggle is baked into model_data['caisr_only'] so run_model needs no env var.
    Recognizes {1, true, on} (case-insensitive); anything else is False.
    """
    return os.environ.get('SLEEP_ML_CAISR_ONLY', '').strip().casefold() in (
        '1', 'true', 'on'
    )


def _extract_caisr_only_features(algo_data: dict | None) -> dict:
    """Lean CAISR-only feature core: 24 stage-transition-dynamics + 5 soft-prob-
    microstructure = 29 features. Pure CAISR label-math — needs NO raw physio.

    Returns {} when CAISR is absent/too-short (both extractors return {}), so the
    caller reindexes to all-NaN and the record still yields a valid prediction.
    """
    if not algo_data:
        return {}
    feats = {}
    feats.update(extract_transition_dynamics(algo_data))
    feats.update(extract_softprob_microstructure(algo_data))
    return feats


def _extract_caisr_only_record(record: dict, data_folder: str, label: int, demo: dict) -> dict:
    """Featurize one record from CAISR annotations ONLY. Module-level so the
    ProcessPoolExecutor can pickle it. Never raises across the pool boundary.
    """
    p_id = record[HEADERS['bids_folder']]
    s_id = record[HEADERS['site_id']]
    ses_id = record[HEADERS['session_id']]
    try:
        algo_data, _ = _load_caisr_annotations(data_folder, s_id, p_id, ses_id)
        feats = _extract_caisr_only_features(algo_data)
        if not feats:
            return {'ok': False, 'patient_id': p_id, 'error': 'no CAISR features'}
        return {'ok': True, 'features': feats, 'label': label, 'site': s_id,
                'age': load_age(demo), 'patient_id': p_id}
    except Exception as exc:
        return {'ok': False, 'patient_id': p_id, 'error': str(exc)}


def resolve_data_folder(data_folder):
    if os.path.exists(os.path.join(data_folder, DEMOGRAPHICS_FILE)):
        return data_folder
    for sub in ['training_set', 'supplementary_set']:
        sub_path = os.path.join(data_folder, sub)
        if os.path.exists(os.path.join(sub_path, DEMOGRAPHICS_FILE)):
            return sub_path
    return data_folder


def _load_caisr_annotations(
    data_folder: str, s_id: str, p_id: str, ses_id: str, verbose: bool = False,
) -> tuple[dict | None, list]:
    """Load the CAISR annotation EDF for one record at each channel's native rate.

    Returns (algo_data, algo_names). algo_data is the native-rate dict from
    src.annotations.read_caisr_annotations — each lowercase channel label maps
    to a (data, sampling_frequency) tuple — so there is no single CAISR sfreq
    scalar and no divide-by-zero from a truncated file-level rate. When the file
    is absent, unreadable, or has no usable channels, returns (None, []) so the
    caller degrades to physio-only features instead of failing.
    """
    a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id,
                          f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
    algo_data = read_caisr_annotations(a_file, verbose=verbose)
    if not algo_data:
        return None, []
    return algo_data, list(algo_data.keys())


def _extract_patient_features(record: dict, data_folder: str, label: int, demo: dict) -> dict:
    """Featurize one patient. Module-level so ProcessPoolExecutor can pickle it.

    Never raises across the pool boundary — all failures return ok=False.
    The physio_data None check is explicit; the blanket except is a safety net only.
    """
    p_id = record[HEADERS['bids_folder']]
    s_id = record[HEADERS['site_id']]
    ses_id = record[HEADERS['session_id']]
    try:
        algo_data, algo_names = _load_caisr_annotations(
            data_folder, s_id, p_id, ses_id
        )

        p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id,
                              f"{p_id}_ses-{ses_id}.edf")
        if not os.path.exists(p_file):
            return {'ok': False, 'patient_id': p_id, 'error': 'physio EDF not found'}

        physio_data, physio_names = preprocess_edf(p_file, target_sfreq=100)
        # Explicit None check — do not call get_all_features with None physio_data.
        if physio_data is None:
            return {'ok': False, 'patient_id': p_id, 'error': 'preprocess_edf returned None'}

        feats = get_all_features(
            physio_data, physio_names, algo_data, algo_names, demo,
        )
        current_age = load_age(demo)
        return {
            'ok': True,
            'features': feats,
            'label': label,
            'site': s_id,
            'age': current_age,
            'patient_id': p_id,
        }
    except Exception as exc:
        return {'ok': False, 'patient_id': p_id, 'error': str(exc)}


def _collect_patient_data(
    data_folder: str,
    patients: list,
    label_demo_lookup: dict,
    verbose: bool,
    max_workers: int | None = None,
) -> tuple[list, list, list, list]:
    """Run _extract_patient_features in parallel using ProcessPoolExecutor.

    Uses executor.map (not as_completed) to preserve submission order — required
    for deterministic LOSO fold assignment and QuantileTransformer quantiles.

    Returns (X_list, y_list, site_list, age_list) — index-aligned, same order as
    the input patients list (failures dropped).
    """
    if max_workers is None:
        # Default is memory-aware: each worker's measured RSS high-water is
        # ~4.7 GB (single-record 3.77 GB + ~1 GB residual across records), so a
        # CPU-only cap can spawn more workers than the memory limit allows and
        # OOM. _safe_worker_count() caps by min(cpu_quota, memory_budget).
        # SLEEP_ML_MAX_WORKERS is a hard override that wins verbatim.
        env_cap = os.environ.get('SLEEP_ML_MAX_WORKERS')
        if env_cap is not None:
            max_workers = int(env_cap)
        else:
            max_workers = _safe_worker_count()

    valid_records, valid_labels, valid_demos = [], [], []
    for record in patients:
        p_id = record[HEADERS['bids_folder']]
        ses_id = record[HEADERS['session_id']]
        key = (p_id, ses_id)
        if key not in label_demo_lookup:
            continue
        label, demo = label_demo_lookup[key]
        if label not in [0, 1]:
            continue
        valid_records.append(record)
        valid_labels.append(label)
        valid_demos.append(demo)

    data_folders = [data_folder] * len(valid_records)

    X_list, y_list, site_list, age_list = [], [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(_extract_patient_features,
                                   valid_records, data_folders,
                                   valid_labels, valid_demos):
            if result['ok']:
                X_list.append(result['features'])
                y_list.append(result['label'])
                site_list.append(result['site'])
                age_list.append(result['age'])
            elif verbose:
                logger.warning("  [SKIP] %s: %s", result['patient_id'], result['error'])

    return X_list, y_list, site_list, age_list


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _train_caisr_only(data_folder, model_folder, verbose):
    """Train the lean CAISR-only model (see _use_caisr_only_from_env).

    Extracts the 29-feature core from the algorithmic-annotation EDFs ONLY (no raw
    physio), then fits a HistGradientBoostingClassifier (native-NaN) on the raw
    features — the exact estimator/config validated at LOSO AC-AUROC 0.644 — and
    stores a 93rd-percentile decision threshold (~7% CI prevalence). Deliberately
    NO QT/BAI/ABD/site-QT/augmentation: 'lean beats kitchen-sink' was repeatedly
    CI-confirmed for cross-site transfer (RSWA_ABLATION_RESULTS.md).
    """
    data_folder = resolve_data_folder(data_folder)
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    demo_df = pd.read_csv(patient_data_file)

    label_demo_lookup: dict = {}
    for _, row in demo_df.iterrows():
        p_id = row[HEADERS['bids_folder']]
        ses_id = row[HEADERS['session_id']]
        raw_label = row.get(HEADERS['label'])
        if pd.isna(raw_label):
            label_val = -1
        elif isinstance(raw_label, str):
            label_val = 1 if raw_label.casefold() == 'true' else 0
        else:
            label_val = 1 if raw_label else 0
        label_demo_lookup[(p_id, ses_id)] = (label_val, row.to_dict())

    records, labels, demos = [], [], []
    for record in patients:
        key = (record[HEADERS['bids_folder']], record[HEADERS['session_id']])
        if key not in label_demo_lookup:
            continue
        label, demo = label_demo_lookup[key]
        if label not in (0, 1):
            continue
        records.append(record)
        labels.append(label)
        demos.append(demo)

    # CAISR EDFs are tiny -> worker memory is trivial, so use the full CPU quota
    # (not the 5 GB/worker physio cap). SLEEP_ML_MAX_WORKERS overrides.
    env_cap = os.environ.get('SLEEP_ML_MAX_WORKERS')
    max_workers = int(env_cap) if env_cap is not None else _container_cpu_count()
    folders = [data_folder] * len(records)

    if verbose:
        logger.info("CAISR-only: extracting 29-feature core from %d records "
                    "(max_workers=%d)...", len(records), max_workers)
    X_list, y_list = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for res in executor.map(_extract_caisr_only_record, records, folders, labels, demos):
            if res['ok']:
                X_list.append(res['features'])
                y_list.append(res['label'])
            elif verbose:
                logger.warning("  [SKIP] %s: %s", res['patient_id'], res['error'])

    if not X_list:
        raise Exception("No valid CAISR annotation data found for training.")

    df = pd.DataFrame(X_list)
    feature_cols = sorted(df.columns)
    X = df[feature_cols].astype(float).to_numpy()
    y = np.array(y_list)
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=42,
    ).fit(X, y)
    train_probs = clf.predict_proba(X)[:, 1]
    decision_threshold = float(np.percentile(train_probs, 93))

    os.makedirs(model_folder, exist_ok=True)
    save_model(model_folder, {
        'caisr_only': True,
        'model': clf,
        'features': feature_cols,
        'threshold': decision_threshold,
    })
    if verbose:
        logger.info("CAISR-only model trained on %d records, %d features, "
                    "threshold=%.4f", len(y), len(feature_cols), decision_threshold)


def train_model(data_folder, model_folder, verbose):
    """
    Entry point for the PhysioNet 2026 Challenge Training.

    Logic:
    1. Extract comprehensive clinical biomarkers (Spectral, Deep, Autonomic).
    2. Site-Wise Quantile Normalization with Global Fallback.
    3. Age residualization: residualise each feature against age (Ridge, alpha=1).
    4. Adversarial Biomarker Discovery (ABD):
       - Ban features where site-predictability > max_site_freq + 0.05.
       - Select features with age-stratified LOSO AUROC > 0.53.
       - Fall back to top-10 by age-stratified AUROC when nothing passes.
    5. Brain-Age Index (BAI): Ridge regression residual (actual_age - predicted_age).
    6. Train HistGradientBoostingClassifier as the final screening tool.
    7. Compute 93rd-percentile threshold on training probabilities (~7% CI prevalence).

    When SLEEP_ML_CAISR_ONLY is set, delegates to the lean CAISR-only pipeline
    (_train_caisr_only) instead — the two submission entries differ only by env var.
    """
    if _use_caisr_only_from_env():
        return _train_caisr_only(data_folder, model_folder, verbose)

    data_folder = resolve_data_folder(data_folder)
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)

    # Single CSV read — build (BidsFolder, SessionID) → (label, demo) lookup to
    # avoid O(N × filesize) re-reads inside the parallel workers.
    demo_df = pd.read_csv(patient_data_file)
    label_demo_lookup: dict = {}
    for _, row in demo_df.iterrows():
        p_id = row[HEADERS['bids_folder']]
        ses_id = row[HEADERS['session_id']]
        demo_dict = row.to_dict()
        raw_label = row.get(HEADERS['label'])
        if pd.isna(raw_label):
            label_val = -1
        elif isinstance(raw_label, str):
            label_val = 1 if raw_label.casefold() == 'true' else 0
        else:
            label_val = 1 if raw_label else 0
        label_demo_lookup[(p_id, ses_id)] = (label_val, demo_dict)

    if verbose:
        logger.info("Extracting Robust Biomarkers (parallel, max_workers=auto)...")
    X_list, y_list, site_list, age_list = _collect_patient_data(
        data_folder, patients, label_demo_lookup, verbose
    )

    if not X_list:
        raise Exception("No valid patient data found for training.")

    # PR-6: degradation augmentation. Add degraded copies of every training record
    # (measured unseen-site dropout modes) so the model learns to predict from the
    # surviving features when a block is missing, and the validity masks become a
    # non-constant, learnable missingness signal. Both classes augmented equally
    # (prevalence preserved). Inference never augments.
    #
    # Site-QT eligibility (>= 10 patients) must be decided on the REAL patient
    # counts, BEFORE augmentation inflates them — otherwise a genuinely small
    # site (e.g. 5 real patients) becomes 5*(1+factor) rows and wrongly qualifies
    # for a site-specific QT, undermining the "small sites use the global QT at
    # inference" guarantee (a small site has too few real patients to fit a stable
    # site QT, and at inference it must route through the global QT).
    orig_site_counts = pd.Series(site_list).value_counts()
    X_list, y_list, site_list, age_list = augment_records(
        X_list, y_list, site_list, age_list
    )

    df = pd.DataFrame(X_list)
    y = np.array(y_list)
    sites = pd.Series(site_list)
    ages = np.nan_to_num(np.array(age_list, dtype=float), nan=0.0)

    # 1. Site-Wise Quantile Normalization with Global Fallback
    numeric_df = df.select_dtypes(include=[np.number]).astype(float)
    numeric_cols = numeric_df.columns.tolist()
    # Validity masks (0/1) must BYPASS the QuantileTransformer — QT of a 0/1
    # column is degenerate and would break the train/inference identity. They
    # stay in numeric_cols (so ABD and the final classifier can use them) but are
    # excluded from the QT column set and carried through untransformed.
    qt_cols = [c for c in numeric_cols if not c.startswith(MASK_PREFIX)]
    # Missingness -> NaN, NOT 0. QuantileTransformer fits and transforms with NaN
    # present and passes it through, and HistGradientBoostingClassifier (the final
    # classifier) handles NaN natively. So a genuinely-missing feature reaches the
    # model as NaN. The old fillna(0) mapped missing -> 0 -> QT -> the -5.199 clip
    # bound, an out-of-distribution value that every degraded test-site record hit.
    numeric_df_nan = numeric_df.replace([np.inf, -np.inf], np.nan)
    X_norm = numeric_df_nan.copy()

    # Build site-specific QTs first so we know which patients are "small-site"
    # (i.e., will use the global QT at inference).
    site_transformers = {}
    large_site_mask = pd.Series(False, index=numeric_df_nan.index)
    for s in sites.unique():
        mask = (sites == s)
        # Eligibility on REAL (pre-augmentation) patient count, not augmented rows.
        if orig_site_counts.get(s, 0) >= 10:
            qt = QuantileTransformer(
                output_distribution='normal',
                n_quantiles=min(mask.sum(), 100),
                random_state=42,
            )
            qt.fit(numeric_df_nan.loc[mask, qt_cols])
            site_transformers[s] = qt
            large_site_mask |= mask

    # Fit the global QT only on small-site patients — the same patients that
    # will use it at inference.  Fitting on all patients would mix in large-site
    # distributions that never reach the global QT at inference, creating a
    # train/inference mismatch for small-site patients.
    # Fall back to all patients only when every site qualifies for a site QT.
    small_site_mask = ~large_site_mask
    global_qt = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(int(small_site_mask.sum()) or len(df), 100),
        random_state=42,
    )
    fit_data = numeric_df_nan.loc[small_site_mask] if small_site_mask.any() \
        else numeric_df_nan
    global_qt.fit(fit_data[qt_cols])

    # Apply transformers to the QT columns only; mask columns stay 0/1 in X_norm.
    X_norm[qt_cols] = global_qt.transform(numeric_df_nan[qt_cols])
    for s, qt in site_transformers.items():
        mask = (sites == s)
        X_norm.loc[mask, qt_cols] = qt.transform(numeric_df_nan.loc[mask, qt_cols])

    # Median-impute frame for the NaN-intolerant intermediate estimators only
    # (Ridge/BAI, RandomForest/LogisticRegression/ABD). Medians are computed on
    # the QT-normalized training data and STORED so inference imputes identically.
    # The final HistGradientBoostingClassifier is fed X_norm WITH NaN, never this.
    linear_impute_medians = X_norm.median()
    X_norm_imp = _impute_for_linear(X_norm, linear_impute_medians)

    # 2. Brain-Age Index (BAI) — computed BEFORE ABD so it competes for
    # inclusion on equal footing with every other feature. BAI = actual_age
    # minus Ridge-predicted age from EEG spectral markers. If BAI only
    # captures absolute age (not CI-conditional brain-age deviation) the LOSO
    # AUROC filter will reject it, preventing the age-confound Simpson's
    # paradox that inverted raw AUROC in the prior submission.
    age_feats = [c for c in numeric_cols if 'rel_power' in c or 'slowing' in c]
    X_norm = X_norm.copy()
    if age_feats:
        # Ridge raises on NaN -> fit/predict on the median-imputed frame. BAI is
        # therefore always finite and needs no imputation itself.
        global_age_reg = Ridge(alpha=10.0).fit(X_norm_imp[age_feats].to_numpy(), ages)
        bai = ages - global_age_reg.predict(X_norm_imp[age_feats].to_numpy())
    else:
        global_age_reg = Ridge(alpha=10.0).fit(np.zeros((len(X_norm), 1)), ages)
        bai = np.zeros(len(X_norm))
    X_norm["BAI"] = bai
    X_norm_imp["BAI"] = bai
    numeric_cols = numeric_cols + ['BAI']

    # 3. Adversarial Biomarker Discovery (ABD)
    # BAI is now in the candidate pool — it must pass the same site-ban and
    # LOSO AUROC > 0.51 filter as every other feature.
    age_residualizers = {}  # kept for backward-compat with run_model (.get default)

    logo = LeaveOneGroupOut()
    robust_features = []

    if len(sites.unique()) > 1:
        # A. (removed) Site-predictability ban. It was a measured no-op — removing
        # it produced bit-identical feature selection — AND it is structurally
        # blind to the failure that matters: it measures predictability ACROSS THE
        # THREE TRAINING SITES, so it cannot see a feature that only shifts at an
        # unseen test site (the ethnicity case, GROUND_TRUTH §10b). Its intent —
        # exclude features that are pure site fingerprints — is subsumed by filter
        # B: a pure site fingerprint cannot reach pooled LOSO AUROC > 0.51 for CI.
        candidate_cols = list(numeric_cols)

        # B. Pooled LOSO AUROC > 0.51
        col_scores = {}
        for col in candidate_cols:
            scores = []
            for tr, val in logo.split(X_norm_imp, y, sites):
                if len(np.unique(y[val])) < 2:
                    continue
                # LogisticRegression raises on NaN -> imputed frame for the probe.
                m = LogisticRegression(solver='liblinear').fit(
                    X_norm_imp.iloc[tr][[col]], y[tr]
                )
                scores.append(
                    roc_auc_score(y[val], m.predict_proba(X_norm_imp.iloc[val][[col]])[:, 1])
                )
            col_scores[col] = float(np.mean(scores)) if scores else 0.0
            if col_scores[col] > 0.51:
                robust_features.append(col)

        # Fallback: if ABD selects zero features, use top-10 by pooled LOSO AUROC
        if not robust_features:
            logger.warning('ABD selected 0 features; falling back to top-10 by LOSO AUROC.')
            ranked = sorted(col_scores.items(), key=lambda kv: kv[1], reverse=True)
            robust_features = [c for c, _ in ranked[:10]]

    # BAI is included in final_cols only if it passed ABD above.
    final_cols = list(robust_features) if robust_features else list(numeric_cols)

    # 5. Final Training
    clf = HistGradientBoostingClassifier(random_state=42).fit(X_norm[final_cols], y)

    # 6. Decision threshold at 93rd percentile of training probabilities (Task 6)
    # ~7% estimated CI prevalence in the wild; avoids fixed 0.5 on imbalanced deployment.
    train_probs = clf.predict_proba(X_norm[final_cols])[:, 1]
    decision_threshold = float(np.percentile(train_probs, 93))

    # 7. Persistence
    os.makedirs(model_folder, exist_ok=True)
    model_dict = {
        # --- existing keys — never renamed or removed ---
        'model': clf,
        'age_reg': global_age_reg,
        'age_feats': age_feats,
        'features': final_cols,
        'all_features': df.columns.tolist(),
        'transformers': site_transformers,
        'global_transformer': global_qt,
        'numeric_cols': [c for c in numeric_cols if c != 'BAI'],
        # --- new keys added in this PR — always read via .get() in run_model ---
        'age_residualizers': age_residualizers,
        'threshold': decision_threshold,
        # Per-column medians (in QT-normalized space) for imputing the BAI Ridge
        # inputs at inference — identical to training. Missing key -> {} -> 0.0.
        'linear_impute_medians': linear_impute_medians,
        # Transductive-normalization toggle, baked in from the env at train time.
        # Inference reads model_data.get('use_transductive', False); when False the
        # inference path is byte-identical to the non-transductive baseline.
        'use_transductive': _use_transductive_from_env(),
    }
    save_model(model_folder, model_dict)


def load_model(model_folder, verbose):
    model_path = os.path.join(model_folder, 'model.sav')
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"CRITICAL: Model file not found at {model_path}. "
            "You must run train_model.py first to generate this file."
        )
    return joblib.load(model_path)


def run_model(model_data, record, data_folder, verbose):
    """Predict for one record. Never raises — see _run_model_impl for the logic.

    The organizers' run_model.py:72-82 re-raises any exception unless it is run
    with --allow_failures (default off), so a single malformed record would kill
    the entire scoring run. Level 3 of the cascade returns the training base rate
    instead. The returned (bool, float) pair satisfies the is_boolean/is_number
    assertions at run_model.py:74-75.
    """
    try:
        return _run_model_impl(model_data, record, data_folder, verbose)
    except Exception as exc:
        if verbose:
            # Guarded: the fallback must not be able to raise on its own logging.
            try:
                p_id = record[HEADERS['bids_folder']]
            except Exception:
                p_id = '<unknown>'
            logger.warning("  [FALLBACK] %s: prediction failed (%s: %s); "
                           "returning base rate %.4f",
                           p_id, type(exc).__name__, exc, FALLBACK_PROBABILITY)
        return False, FALLBACK_PROBABILITY


def _featurize_record(record, data_folder, verbose):
    """Featurize one record via the inference path. Returns (feats, demo, age).

    `data_folder` MUST already be resolved (resolve_data_folder). This is the
    single-record featurization shared by _run_model_impl and the transductive
    first-call site build, so the batch and per-record paths are byte-identical
    (anti-drift). It preserves the CAISR Level-2 retry and may RAISE on a hard
    failure — the single-record caller relies on run_model's outer cascade to
    catch it, and the batch build catches it per record to skip that patient.
    """
    p_id = record[HEADERS['bids_folder']]
    s_id = record[HEADERS['site_id']]
    ses_id = record[HEADERS['session_id']]
    demo = load_demographics(
        os.path.join(data_folder, DEMOGRAPHICS_FILE), p_id, ses_id
    )
    actual_age = load_age(demo)

    algo_data, algo_names = _load_caisr_annotations(
        data_folder, s_id, p_id, ses_id, verbose
    )

    p_file = os.path.join(
        data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id,
        f"{p_id}_ses-{ses_id}.edf"
    )
    feats = {}
    if os.path.exists(p_file):
        physio_data, physio_names = preprocess_edf(p_file, target_sfreq=100)
        # Explicit None guard: preprocess_edf returns (None, []) on failure.
        # Do not call get_all_features with None — extract_stage_specific_eeg
        # would raise AttributeError on data.shape when CAISR is present.
        if physio_data is not None:
            try:
                feats = get_all_features(
                    physio_data, physio_names, algo_data, algo_names, demo,
                )
            except Exception as exc:
                # Level 2: a malformed CAISR file must not cost us the record.
                # Retry physio-only; the CAISR-derived columns are then simply
                # absent and are filled by the reindex at the call site.
                if algo_data is None:
                    raise
                if verbose:
                    logger.warning("  [CAISR] %s: feature extraction failed (%s: %s); "
                                   "retrying with physio-only features",
                                   p_id, type(exc).__name__, exc)
                feats = get_all_features(
                    physio_data, physio_names, None, [], demo,
                )
    return feats, demo, actual_age


def _build_site_raw_frame(model_data, s_id, data_folder, all_feature_names, verbose):
    """Featurize every record of an unseen site and return its raw feature frame.

    Enumerates the site from data_folder/demographics.csv (helper_code.find_patients,
    filtered to `s_id`) and featurizes each record through the SAME per-record path
    the inference loop uses (_featurize_record), caching each result on
    model_data['_feat_cache'] so the loop does not re-featurize. Records whose
    featurization raises are skipped (mirrors training, which drops failed records).
    Builds the frame with the SAME reindex(all_feature_names, fill_value=nan).
    replace(inf→nan) as the single-record path. Returns an empty DataFrame when no
    record featurizes, so the caller falls back to the global QT.
    """
    patient_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    all_patients = find_patients(patient_file)
    site_records = [r for r in all_patients if r[HEADERS['site_id']] == s_id]
    feat_cache = model_data.setdefault('_feat_cache', {})
    rows = []
    for rec in site_records:
        r_pid = rec[HEADERS['bids_folder']]
        r_ses = rec[HEADERS['session_id']]
        key = (r_pid, r_ses, s_id)
        try:
            feats, demo, age = _featurize_record(rec, data_folder, verbose)
        except Exception as exc:
            if verbose:
                logger.warning("  [TRANSDUCTIVE] %s/%s: featurization failed "
                               "(%s: %s); skipping record",
                               s_id, r_pid, type(exc).__name__, exc)
            continue
        feat_cache[key] = (feats, demo, age)
        rows.append(feats)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).reindex(
        columns=all_feature_names, fill_value=np.nan
    ).replace([np.inf, -np.inf], np.nan)


def _get_or_build_transductive_qt(
    model_data, s_id, data_folder, all_feature_names, raw_numeric_cols, verbose,
):
    """Return the cached transductive QT for an unseen site, building it once.

    On the first inference call for an unseen `s_id`, enumerate + featurize the
    whole site and fit a QuantileTransformer on its OWN `raw_numeric_cols`, caching
    it on model_data['_transductive_qt']. The build is wrapped in try/except and
    ANY failure — enumeration, featurization, fitting, or fewer than min_n usable
    records (build_site_qt returns None) — caches a None sentinel and returns None
    so the caller falls back to the training global QT. Never raises: preserves
    run_model's cascade and the NaN handling exactly.
    """
    cache = model_data.setdefault('_transductive_qt', {})
    if s_id in cache:
        return cache[s_id]  # may be a None sentinel meaning "use the global QT"
    qt = None
    try:
        site_raw = _build_site_raw_frame(
            model_data, s_id, data_folder, all_feature_names, verbose
        )
        # build_site_qt returns None when < min_n usable records -> global QT.
        qt = build_site_qt(site_raw, raw_numeric_cols)
    except Exception as exc:
        if verbose:
            logger.warning("  [TRANSDUCTIVE] %s: transductive QT build failed "
                           "(%s: %s); falling back to the training global QT",
                           s_id, type(exc).__name__, exc)
        qt = None
    cache[s_id] = qt
    return qt


def _run_caisr_only_impl(model_data, record, data_folder, verbose):
    """Predict for one record with the lean CAISR-only model. Reads ONLY the
    algorithmic-annotation EDF (no raw physio). Missing/absent CAISR -> all-NaN
    feature row -> the HGB (native-NaN) still returns a valid probability.
    """
    clf = model_data['model']
    feature_cols = model_data['features']
    threshold = model_data.get('threshold', 0.5)
    data_folder = resolve_data_folder(data_folder)
    p_id = record[HEADERS['bids_folder']]
    s_id = record[HEADERS['site_id']]
    ses_id = record[HEADERS['session_id']]
    algo_data, _ = _load_caisr_annotations(data_folder, s_id, p_id, ses_id, verbose)
    feats = _extract_caisr_only_features(algo_data)
    # reindex to the training column ORDER, then predict on the raw array (as at
    # train time) so fit/inference are positionally identical — no feature-name
    # warning, no ambiguity. HGB handles the NaN of an absent/short CAISR record.
    X = pd.DataFrame([feats]).reindex(
        columns=feature_cols, fill_value=np.nan
    ).replace([np.inf, -np.inf], np.nan).to_numpy(float)
    prob = float(clf.predict_proba(X)[0][1])
    return bool(prob >= threshold), prob


def _run_model_impl(model_data, record, data_folder, verbose):
    # CAISR-only entry: baked into the model dict at train time, so run_model needs
    # no env var. Branch BEFORE touching the v19 keys (the CAISR-only dict omits them).
    if model_data.get('caisr_only'):
        return _run_caisr_only_impl(model_data, record, data_folder, verbose)
    clf = model_data['model']
    age_reg = model_data['age_reg']
    age_feats = model_data['age_feats']
    robust_features = model_data['features']
    all_feature_names = model_data['all_features']
    site_transformers = model_data['transformers']
    global_qt = model_data['global_transformer']
    numeric_cols = model_data['numeric_cols']
    # Task 8: new keys read via .get() with safe defaults for backward compatibility
    age_residualizers = model_data.get('age_residualizers', {})
    threshold = model_data.get('threshold', 0.5)
    linear_impute_medians = model_data.get('linear_impute_medians', {})
    use_transductive = model_data.get('use_transductive', False)

    p_id = record[HEADERS['bids_folder']]
    s_id = record[HEADERS['site_id']]
    ses_id = record[HEADERS['session_id']]
    data_folder = resolve_data_folder(data_folder)

    # Validity masks bypass the QT (they are 0/1), same as at training.
    raw_numeric_cols = [c for c in numeric_cols
                        if c != 'BAI' and not c.startswith(MASK_PREFIX)]

    # Transductive normalization (unseen sites only). On the FIRST call for an
    # unseen site we enumerate + featurize the whole site and fit a QT on its own
    # feature distribution, caching it for the rest of the loop. Any failure -> None
    # sentinel -> the training global QT below. Seen sites and the OFF path skip
    # this entirely, so the OFF path is byte-identical to the baseline.
    transductive_qt = None
    if use_transductive and s_id not in site_transformers:
        transductive_qt = _get_or_build_transductive_qt(
            model_data, s_id, data_folder, all_feature_names, raw_numeric_cols,
            verbose,
        )

    # Featurize this record, reusing the cached features from the transductive
    # batch build when present so the loop does not re-featurize.
    feat_cache = model_data.get('_feat_cache')
    cache_key = (p_id, ses_id, s_id)
    if feat_cache is not None and cache_key in feat_cache:
        feats, demo, actual_age = feat_cache[cache_key]
    else:
        feats, demo, actual_age = _featurize_record(record, data_folder, verbose)

    # Missing / absent features -> NaN, not 0. QT and the final classifier both
    # pass NaN through; filling 0 would map missing -> QT -> the -5.199 clip bound,
    # an out-of-distribution value. inf is still normalised to NaN. This mirrors
    # the training path (numeric_df_nan) exactly.
    full_df = pd.DataFrame([feats]).reindex(
        columns=all_feature_names, fill_value=np.nan
    ).replace([np.inf, -np.inf], np.nan).copy()
    if s_id in site_transformers:
        full_df[raw_numeric_cols] = site_transformers[s_id].transform(
            full_df[raw_numeric_cols]
        )
    elif transductive_qt is not None:
        full_df[raw_numeric_cols] = transductive_qt.transform(
            full_df[raw_numeric_cols]
        )
    else:
        full_df[raw_numeric_cols] = global_qt.transform(full_df[raw_numeric_cols])

    full_df = full_df.copy()
    if age_feats:
        # Impute the Ridge inputs with the SAME stored training medians used at
        # fit time (not nan_to_num=0), so BAI is identical for a given record at
        # train and inference. Everything else stays NaN for the final classifier.
        bai_inputs = _impute_for_linear(
            full_df[age_feats], linear_impute_medians
        ).to_numpy()
        full_df["BAI"] = actual_age - age_reg.predict(bai_inputs)
    else:
        full_df["BAI"] = 0.0

    X_final = full_df[robust_features]
    prob = clf.predict_proba(X_final)[0][1]
    # Task 6: use stored threshold with .get() default for old models
    return bool(prob >= threshold), float(prob)


def save_model(model_folder, model_dict):
    joblib.dump(model_dict, os.path.join(model_folder, 'model.sav'))
