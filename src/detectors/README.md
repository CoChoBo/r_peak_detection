# Detectors

Each detector exposes the same function:

```python
def detect_rpeaks(signal: np.ndarray, fs: float) -> np.ndarray:
    ...
```

Implemented detectors:

- `pan_tompkins.py`
- `elgendi.py`
- `kf_proposed.py`
- `multievent_uncertainty.py`

Threshold variants are exposed in the detector registry:

- `pan_tompkins_original` (SPKI/NPKI dual adaptive)
- `pan_tompkins_pt` (global median+MAD threshold)
- `pan_tompkins_ptpp` (local median+MAD threshold)
- `elgendi` (global offset threshold, paper-style)
- `elgendi_offset_local` (local-mean offset variant)
- `elgendi_mad_local` (local median+MAD variant)
- `kf_proposed` (local median+MAD on KF-QRS energy)
- `kf_proposed_global_mad` (global median+MAD on KF-QRS energy)
- `multievent_uncertainty` (multi-event MA + uncertainty minimization)

You can import by name from `src/detectors/__init__.py` via `DETECTORS`.
