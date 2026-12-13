# Dossier validation — 13 December 2026

Checks actually run in the authoring environment:

- `python3 -m unittest discover -s reference -v`: **5/5 tests passed** for illustrative cost arithmetic.
- `python3 reference/cost_model.py`: completed; default packed-library estimate 582,400,000 bytes; arithmetic comparison 200,000,000 vs 204,800 FLOPs for different operations (not a speedup claim).
- `python3 reference/validate_bundle.py`: passed; 16 work packages have acyclic, resolved dependencies; 14 experiment records are planned and reference existing work packages; all five example JSON records validate under the draft schemas using JSON Schema Draft 2020-12.

These are dossier integrity checks, not implementation, semantic proof validation, model training or experimental results. No repository or GB10 changes were made. The source PDFs were copied for local review; the attached source material has not received an independent complete proof audit.
