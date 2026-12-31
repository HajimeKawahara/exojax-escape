# Reading the KELT-9 b studies

Use the project reader from the repository root. Its environment stays separate
from the atmospheric models. To recreate it, run these commands once.

```sh
python -m venv results/mceg-0.5.0
results/mceg-0.5.0/bin/python -I -m pip install -r mceg/requirements.txt
```

MCEG 0.5.0 checks model comparisons and reads the decision points in the
later pressure studies. Use the explicit reader below throughout. The
Balmer study uses goal progress from MCEG 0.3.2. The original calculations
retain their historical recording context. The `preservation` and `release`
contexts identify the migration snapshot and final archive respectively.

The [Balmer study](kelt9b_balmer.yaml) records the answer and remaining
questions. Its `interpretation` decision separates the joint spectral result
from transfer and momentum balance. The [final manifest](../evidence/kelt9b_balmer/final.json)
pins the tables and figure book and references three private replay archives.
See [reproduction](../../doc/kelt9b_balmer.md#reproduction) for both trial checks.

The default trial store contains a separate compacted history. Pass
`--store results/mceg-balmer-032/store` to verify the Balmer link. Without
this option, `resume` still shows the contract and reports the trial pin as
`UNKNOWN`. To search both stores, include `--store results/trial-store` too.

```sh
reader=results/mceg-0.5.0/bin/mceg
study=mceg/studies/kelt9b_balmer.yaml
store=results/mceg-balmer-032/store
"$reader" state "$study" --since HEAD
"$reader" state "$study" --verify mceg/studies/kelt9b_balmer.release.json
"$reader" resume --store "$store" -k retry_unheated --related
"$reader" state mceg/studies/kelt9b_one_column.yaml --verify mceg/studies/kelt9b_one_column.release.json
```

## Additional observations and local studies

The independent reports cover the [2019](../../doc/kelt9b_carmenes_2019.md)
and [2021](../../doc/kelt9b_carmenes_2021.md) CARMENES emission checks and
the [CARMENES](../../doc/kelt9b_carmenes_transit.md) and
[HARPS-N](../../doc/kelt9b_harpsn_transit.md) transit reductions.

The researcher placed the 2018 July 3 PEPSI visit on hold pending rights
clearance. Keep the delivery, extracts and all dependent results private.
This includes the historical joint NLTE, upper boundary and shared support
studies, their reports, MCEG records, tables and figures. The original
releases retain their inputs for local verification. Do not use this visit
in new fits or releases while the hold applies. A comparison without the
visit requires refitting and a new record.

## Shared upper atmosphere and circulation

The [transport report](../../doc/kelt9b_transport.md) and
[historical record](../investigations/kelt9b_transport.yaml) describe the
conditional A262u1 result. The model Study, export, chain files and review
attempts stay in the private project store. Check the release and the
independent report separately. A failed or blocked check prevents acceptance.

```sh
reader=$PWD/results/mceg-0.5.0/bin/mceg
delivery=$PWD/results/transport-20261231/delivery
(cd "$delivery/candidate" && "$reader" state mceg/studies/transport.yaml --root . \
  --require-deliverable model --verify release.json)
"$reader" acceptance "$delivery/candidate" \
  --report "$delivery/reviews/adjudication/report.json" --require-pass --json
```

## Interpreting the results

The primary joint fit, prediction of Hβ from Hα, robustness and preference for
G over M1 have distinct assessments. The nominal fit cannot settle the other
questions. The `baseline` decision retains M1 under the paired rule. The
`physical_scope` decision limits the interpretation of the local energy test.
The device check concerns one integration replicate. It does not reject a
physical model.

The original unheated P calculation failed at update three. Its assessment
`pcold` must still fail the support check. The follow-up records how the
separate `pcoldretry` calculation recovered that knot. Neither result alone
establishes predictive accuracy.

This migration preserves the 31 assessments present in the working record
at the time of capture and restores the failed P attempt from the saved log.
Earlier exploratory reviews remain available in Git. For example, inspect
`git show 5ad1cc4:mceg/investigations/kelt9b_balmer.yaml` together with
the report at the same commit.

## Checking and extending the evidence

The [archive manifest](../evidence/kelt9b_balmer/archive.json) pins the report,
protocol, saved code, tables and selected numerical inputs at migration.
The private store contains the smaller files. Four large grids remain at
the paths in `references`. Preserve their original bytes. This is a partial
research snapshot. Reproducing the experiment requires additional private
observations and the original environment.

```sh
trial=86e5fcde6b6944e89c96736e45feca07
"$reader" trial verify "$trial" --store "$store" --work .
tmp=$(mktemp -d)
"$reader" trial restore "$trial" --store "$store" --work . --root "$tmp/snapshot"
"$reader" trial restore "$trial" --store "$store" --work . --outputs --root "$tmp/outputs"
cmp mceg/evidence/kelt9b_balmer/archive.json "$tmp/outputs/mceg/evidence/kelt9b_balmer/archive.json"
cp -R mceg/evidence "$tmp/snapshot/mceg-evidence"
"$reader" evidence capture results/balmer-20261227/tables/sensitivity.csv \
  --where model=G --root "$tmp/snapshot" --output mceg-evidence/kelt9b_balmer/g_gain.json --verify
```

Study checks verify the pinned extracts and manifest. The commands above
also check the archived bytes and reproduce the selected gain rows. The two
log extracts retain line numbers. The retry budget preserves the original
JSON fields. Other results cite the archived report where no separate extract
was prepared. The transport extract includes controls. For the thirteen
joint states, select tags `MZG_base_00` through `MZG_base_12` exactly.

For later results, capture a new selection under a fresh path. Add the printed
sources and artifact pins to the new Evidence. Keep the existing archive,
older snapshots and Decision pins unchanged. Link the new assessment to the
appropriate goal and compare the state before committing. A changed claim or
decision needs its own scientific review.
