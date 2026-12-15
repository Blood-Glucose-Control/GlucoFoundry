# Issue #191: non-T1D dataset umbrella

Handoff note for the T2D / prediabetes / normoglycemic dataset expansion.
GitHub issues are the source of truth; this note records sequencing and
findings that don't belong in public docs.

## Issue map

| Issue | Scope | Depends on |
|---|---|---|
| #200 | Dataset onboarding gate: checklist, Copilot instructions, contract suite, READMEs; merged in #215 | — |
| #201 | String `diabetes_type` vocabulary (`t1d`, `t2d`, `prediabetes`, `normoglycemic`, `no_diagnosis`, …) and `DEMOGRAPHIC_VALUE_MAP`; merged in #217 | — |
| #202 | Direct-download (`URL`) source type with checksums | — |
| #214 | CGMacros `bio.csv` demographics | #201 |
| #206 | BIG IDEAs (`big_ideas`) | #200; #201 for labels |
| #207 | BUT CGM (`but_cgm`) | #200; #201 for labels |
| #208 | Colás 2019 (`colas_2019`) | #200; #201 for labels |
| #209 | Hall 2018 (`hall_2018`) | #200; #201 for labels |
| #210 | Sugimoto 2025 (`sugimoto_2025`; listed as "Kuroda") | #200; #201 for labels |
| #213 | ShanghaiT2DM (`shanghai_t2dm`) | #200; #201 for labels; licence confirmation |
| #211 | Park 2025: scoping only (public cgmdb data is Wu 2025 meal windows) | decision |
| #212 | Metwally 2024: scoping only (release is OGTT windows) | decision |

Related, not sub-issues of #191:
- #203: backfill synthetic loader tests for aleppo/brown/lynch, which removes the contract-suite exemptions.
- #204: move patient-ID prefixes into `DatasetSpec`.
- #205: Tamborlane loader ignores `DeviceDtTm`, so it assigns synthetic timestamps.

## Recommended order

The prerequisites are on `main`: #200 provides the onboarding gate and #201
provides the label vocabulary.

1. #214 is the next dataset slice. CGMacros is already loaded, so this is the cheapest win for labelled non-T1D data.
2. Loaders with clean licences and labels: #209 (Hall), #206 (BIG IDEAs), #207 (BUT CGM), #208 (Colás).
3. #210, then #213 once its licence is confirmed. #202 is optional and can land at any point. Retrofitting the open-access loaders to it is a small follow-up.
4. #211 and #212 only after a scoping decision.

## Findings worth remembering

- Fact-check sources: PhysioNet landing pages, the PLOS supporting-information files, the Zenodo and figshare APIs, and cgmdb.stanford.edu. The details are written into each sub-issue body.
- Diabetes status comes from the sources in three forms: a label column (Hall), a source-defined HbA1c rule with released HbA1c (CGMacros, BIG IDEAs), or a cohort-level inclusion criterion (ShanghaiT2DM, BUT CGM, Colás, Sugimoto). Apply each source's own rule; thresholds differ between sources.
- Hall 2018 is reused by Sugimoto 2025 as its validation set, so don't treat them as independent cohorts.
- Park 2025, Metwally 2024 and Wu 2025 come from the same Stanford trial (NCT03919877), so participants likely overlap.
- Local raw copies of Colás and Hall exist on the lab machine under `cache/data/`. Earlier EDA notebooks for both are in git history (`f44be4d:docs-internal/notebooks/0.02-cjr-colas_eda.ipynb`, `0.03-cjr-hall_eda.ipynb`).
