# Detectors

Put each R-peak detector in a separate file.

Recommended:

- `method_1.py`
- `method_2.py`
- `method_3.py`

Keep the same function signature for all methods, for example:

```python
def detect_rpeaks(signal: np.ndarray, fs: float) -> np.ndarray:
    ...
```
