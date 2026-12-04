# AUGUR: maintained historical evidence for security-alert session ranking

The historical snapshots remain unchanged. Portable, versioned entry points are
provided under `portable/`, with original prepared numerical fixtures and saved
validation/test scores. Start in a fresh directory and install the pinned runtime:

```sh
python -m pip install -r requirements-reproduction.txt
python run_reproduction.py --output-dir reproduced --include-training
```

The run checks state contracts and streaming invariants; 36 archived metric rows;
240 original validation cutoffs; 80 entity-switch cells; 80 original-expression
matched-control cells; and frozen numerical inference for 3,520 sessions. The
training option fits all three main forests and three protocol experts for the
supplied 4/2/2 fold/seed from original prepared matrices, seals validation cutoffs,
then compares test predictions with the frozen reference. It does not select a
configuration using test results. Omit the flag for score/inference checks only.

## Historical evidence and investigation queues in v105

Run this command from the repository root with Python 3.8 or later. It reads the bundled data files and uses only the standard library.

```sh
python reproduce_appendix.py
```

- Compare history windows in the Harrison and Wilson examples and audit within-group ordering for AIT single-alert sessions using archived features and ranks. [Appendix A.1 inputs and commands](appendix_prefix/README.md)
- Count the AIT sessions, steps and cases gained, lost or covered by both queues for each of five seeds. [Appendix A.3 inputs and commands](appendix_a3/README.md)
- Calculate when each of 16 AIT cases first fits its eight-hour shift's review capacity. [Appendix A.3 shift checks](appendix_shifts/README.md)
- Count positive admissions in four held-out environments. Rebuild all 60 queue positions across two CICIDS2017 shifts and three scorers from frozen scores for 55 candidate sessions, then compare stage coverage. [Appendices A.2 and A.4 inputs and commands](appendix_transfer_replay/README.md)
- Reconstruct 49,305 session scores and their associated 5% record-budget decisions for CATS and two tree models from 77 saved alert-score arrays across seven streams. [Inputs and verification scope](cross_source_audit/README.md)

## Scope of numerical reproduction

See [portable/README.md](portable/README.md) for separate commands and provenance.
This is not a claim of all-fold retraining or raw-data-to-table reproduction.
Repeating the full study from provider logs requires raw text preparation,
encoding, label reconstruction and the adapted baseline pipelines. AutoLabel and
CERT provide metric summaries. Reproducing their sample-level predictions and
running the monitoring service require additional inputs. Historical input snapshots are supplied for
traceability, not represented as standalone raw-data entry points.
