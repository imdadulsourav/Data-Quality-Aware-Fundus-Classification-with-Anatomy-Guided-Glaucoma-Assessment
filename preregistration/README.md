# Pre-registration of the confirmatory REFUGE test

`PREREG_LOCK.json` is the lock file written by notebook 03 (Phase 16.0) when the protocol was fixed, before any
confirmatory image was read. It holds the protocol, its SHA-256 and the lock time (2026-10-26 05:38:42 UTC). The
protocol is reproduced in the supplementary material (Section S2, Table S1).

The hash is computed over the protocol dictionary only (paths are not part of it):

```python
import hashlib, json
lock = json.load(open("preregistration/PREREG_LOCK.json"))
h = hashlib.sha256(json.dumps(lock["protocol"], sort_keys=True, ensure_ascii=True).encode()).hexdigest()
print(h)                     # 96c235010e5fbb58df52a5f61c77bce32b0f00f90a315f9831c153c2e32a2bf5
print(h == lock["sha256"])   # True
```

The same dictionary is written out in `src/confirmatory_B/b16_prereg.py`, which compares its hash with
`PREREG_SHA256_DECLARED` and stops on a mismatch. Notebook 04 reads the protocol read-only
(`src/headline_C/c16_prereg_readonly.py`).

Deviation, reported in the paper (Section 3.6): the protocol expected the 1,200 REFUGE challenge images; the Kaggle copy
carries labels only for the training and validation parts, so the analysed set is the 800 labelled photographs. The
hypothesis, decision rule, endpoint and success criterion were not changed.
