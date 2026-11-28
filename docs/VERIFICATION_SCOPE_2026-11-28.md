# Scope of the editorial and aggregate consistency review

Date: 28 November 2026

This record describes the current AI-assisted editorial review of the supplied
files. It is separate from the author's statement about AI use in preparing the
original manuscript. ChatGPT assisted this current review with file inspection,
aggregate numerical checks, disclosure-document revisions and package assembly.

## Checks completed on supplied files

The supplied public-release validator passed all 53 baseline manifest hashes
and 188 aggregate numerical checks across 37 conditions and 626 institution
evaluations. The checks reproduced cohort totals of 830 participants, including
376 ASD and 454 controls, grouped into 17 institutions.

Additional calculations, separate from that validator, checked 626 confusion
matrix totals, 2504 metrics derived from those confusion counts, and the three
primary combined-minus-reference AUC differences and exact center-level
sign-flip and Holm-adjusted p-values. All matched the stored aggregate outputs.
These calculations used stored aggregate data. No source-data retrieval or
model refitting was performed during this review.

All eight submission TIFF files matched the archived figure files byte for
byte. All ten supplementary CSVs matched the archived aggregate result tables.
The outer supplied package's 17 inventory hashes also matched.

Machine-readable results are recorded in
../provenance/EDITORIAL_AGGREGATE_CHECK_2026-11-28.json.

## Scope of the reported archived-feature refit

The final manuscript describes a separate archived-feature logistic-regression
refit and matching of 2490 participant scores, classes and labels. The supplied
attachments contain no supporting comparison log, archived feature matrix,
participant predictions, fresh-refit predictions, split memberships, fold
checkpoints or executed full-analysis notebook for that claim. The supplied
pilot notebook has no saved execution counts or outputs and represents a
different, smaller feasibility pipeline.

This finding is limited to the materials supplied for this review. It does not
establish that the author's reported refit did not occur or that evidence is
unavailable elsewhere. A dated comparison report and its referenced inputs and
outputs would permit a separate assessment of that statement.

## Limits

Aggregate consistency does not establish the correctness of participant-level
source data, reconstruct original model training, or verify original execution
history. The current review is AI-assisted and must not be described as
independent human scientific verification. Final author verification and
approval of the complete revised submission remain unresolved in the supplied
evidence. Original provenance files have been retained unchanged as historical
records.
