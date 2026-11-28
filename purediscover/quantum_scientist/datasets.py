"""Dataset registry — every loader that exists, tagged with what kind of problem it is."""
from purediscover.quantum_frontier_ext.loaders import (
    load_hydrides_experimental_verified_remote,
    load_hydrides_experimental_remote, load_hydrides_dft_remote,
    load_hydrides_unified_remote,
    load_wrona_composition_remote,
    load_high_lambda_hydrides_remote,
    load_figshare_remote, load_zenodo_remote,
    load_nist_jarvis_hydride_remote,
    load_eliashberg_hydrides, load_eliashberg_real_only, load_eliashberg_all,
    load_ligo_events, load_muon_g2, load_hepdata_table,
    load_qdataset_calibration,
    load_figshare_hydride_remote,
)
from purediscover.quantum_scientist.data_pull import load_generic_hydride_csv


def _wrap(fn, **meta):
    def _load():
        d = fn()
        d.update(meta)
        return d
    return _load




def _merge_datasets(*datasets):
    """Concatenate multiple loader dicts with the same columns."""
    import numpy as np
    if not datasets:
        raise ValueError("no datasets to merge")
    columns = datasets[0]["columns"]
    target = datasets[0]["target"]
    Xs, ys = [], []
    for d in datasets:
        if d["columns"] != columns:
            raise ValueError(
                f"column mismatch: {d['columns']} vs {columns}"
            )
        Xs.append(d["X"])
        ys.append(d["y"])
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    return {
        "X": X, "y": y,
        "columns": columns, "target": target,
        "n": len(y),
        "source": "merged",
        "provenance": {
            "dataset": "merged",
            "sources": [d.get("source") for d in datasets],
            "n_each": [d["n"] for d in datasets],
        },
    }


DATASETS = {
    # Primary hydride dataset — 227 real measurements
    "hydrides_real": _wrap(
        load_eliashberg_real_only,
        kind="real_measurement",
        target="Tc_K",
        features=("lambda", "omega_log", "mu_star"),
        n_expected=227,
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    # Hydrides including synthetic — for pipeline validation only
    "hydrides_mixed": _wrap(
        load_eliashberg_all,
        kind="mixed_real_and_synthetic",
        target="Tc_K",
        features=("lambda", "omega_log", "mu_star"),
        n_expected=2761,
        regime="superconductivity",
        benchmark="allen_dynes",
        circular_warning=("92% synthetic; do not report as validation of "
                          "any formula against Allen-Dynes on real data"),
    ),
    # LIGO ringdown — 2 events with derived target
    "ligo_ringdown": _wrap(
        load_ligo_events,
        kind="real_measurement",
        target="f_ringdown_bcw",
        features=("M_final", "a_final"),
        n_expected=2,
        regime="gravitational_waves",
        benchmark="kerr_qnm",
        circular_warning=("target derived from input by BCW — fitting it "
                          "recovers the derivation, not physics; needs GWTC-3"),
    ),
    # Qiskit simulator calibration
    "qdataset_S_1q_X": _wrap(
        lambda: load_qdataset_calibration("S_1q_X"),
        kind="simulator_calibration",
        target="col_last",
        features=None,
        n_expected=None,
        regime="quantum_hardware",
        benchmark=None,
    ),
    # HEPData tables — REMOVED from auto-run.
    # These are uncertainty breakdown tables for a single cross-section
    # measurement. The "features" are systematic uncertainty components,
    # the "target" is another uncertainty component. There is no physical
    # functional relation to discover. Fitting them produces meaningless
    # low-RMSE results (fitting noise to noise). Re-enable only after
    # a manual specification of which column is the physical target and
    # which columns are physical features.
    #
    # "hepdata_1":  _wrap(lambda: load_hepdata_table(1),
    #                     kind="published_table", regime="particle_physics",
    #                     benchmark=None),
    # "hepdata_5":  _wrap(lambda: load_hepdata_table(5),
    #                     kind="published_table", regime="particle_physics",
    #                     benchmark=None),
    # "hepdata_20": _wrap(lambda: load_hepdata_table(20),
    #                     kind="published_table", regime="particle_physics",
    #                     benchmark=None),
    # ---- Remote datasets (pulled on first use) ----
    # Uncomment/rename after identifying a target paper.

    # "hydrides_figshare": _wrap(
    #     lambda: load_figshare_remote(28856786, file_id=56557823),
    #     kind="real_measurement",
    #     regime="superconductivity",
    #     benchmark=None,
    #     remote=True,
    # ),
    # "nist_jarvis_hydride": _wrap(
    #     load_nist_jarvis_hydride_remote,
    #     kind="dft_calculation",
    #     regime="superconductivity",
    #     benchmark=None,
    #     remote=True,
    # ),
    "hydrides_figshare": _wrap(
        lambda: load_figshare_hydride_remote(),
        kind="real_measurement",
        regime="superconductivity",
        benchmark=None,
        remote=True,
    ),
    "hydrides_high_lambda": _wrap(
        lambda: load_high_lambda_hydrides_remote(),
        kind="real_measurement",
        regime="superconductivity",
        benchmark="allen_dynes",
        remote=False,
    ),
    "hydrides_with_high_lambda": _wrap(
        lambda: _merge_datasets(
            load_eliashberg_real_only(),
            load_high_lambda_hydrides_remote(),
        ),
        kind="real_measurement",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_wrona": _wrap(
        lambda: load_wrona_composition_remote(),
        kind="real_measurement",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_unified": _wrap(
        lambda: load_hydrides_unified_remote(),
        kind="real_measurement",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_experimental": _wrap(
        lambda: load_hydrides_experimental_remote(),
        kind="real_measurement",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_dft": _wrap(
        lambda: load_hydrides_dft_remote(),
        kind="dft_calculation",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_experimental_verified": _wrap(
        lambda: load_hydrides_experimental_verified_remote(),
        kind="real_measurement",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "lanthanide_dft": _wrap(
        lambda: load_generic_hydride_csv("data/quantum/eliashberg/lanthanide_dft.csv"),
        kind="dft_calculation",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "mh18_dft": _wrap(
        lambda: load_generic_hydride_csv("data/quantum/eliashberg/mh18_dft.csv"),
        kind="dft_calculation",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_dft_clean": _wrap(
        lambda: load_generic_hydride_csv(
            "data/quantum/eliashberg/hydrides_dft_clean.csv"
        ),
        kind="dft_calculation",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_lanthanide_regime": _wrap(
        lambda: load_generic_hydride_csv("data/quantum/eliashberg/hydrides_lanthanide_regime.csv"),
        kind="dft_calculation",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_mh18_regime": _wrap(
        lambda: load_generic_hydride_csv("data/quantum/eliashberg/hydrides_mh18_regime.csv"),
        kind="dft_calculation",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
    "hydrides_mid_regime": _wrap(
        lambda: load_generic_hydride_csv(
            "data/quantum/eliashberg/hydrides_mid_regime.csv"
        ),
        kind="dft_calculation",
        regime="superconductivity",
        benchmark="allen_dynes",
    ),
}
