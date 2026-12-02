# Reproducibility verification of OWID analytical inputs

## Overview

This directory documents a verification of the historical Our World in Data (OWID) COVID-19 source data and the reproducibility of the study's analytical inputs. The verification successfully reconstructed the archived weekly analytical dataset using a version-controlled OWID source and the original data-preparation logic.

## Verification results

The recovered OWID file matches the recorded notebook data fingerprint: **237 real countries, 395,311 country-date rows, and dates from 2020-01-01 to 2024-08-14**.

Repeating the original coverage checks, Tier 1 country selection, duplicate handling, weekly aggregation, and alignment audit reproduced:

- **2,904 weekly rows across 12 countries**;
- all three archived weekly indicators and their missingness patterns; and
- the archived temporal alignment results.

Numerical comparisons used relative and absolute tolerances of **1e-12**. These checks provide evidence that the archived analytical inputs can be consistently reconstructed from the identified historical OWID source.

## Data provenance and scope

The historical OWID CSV was identified and verified on **8 October 2026** using commit `f0d53320b19703cf565940d8269181a8423d7032`. The last CSV update at that commit was **19 August 2024 at 21:06:55 UTC**. Source URLs, checksums, and the verification date are recorded in `owid_provenance.json`.

The original notebook accessed `master/public/data/owid-covid-data.csv` directly. Its original download timestamp and raw-file checksum were not separately retained; therefore the recovered file cannot be established as byte-for-byte identical to the original download. This does **not** affect the documented agreement of the reconstructed and archived analytical inputs.

This verification covers source recovery and analytical-input reconstruction. It did **not** rerun the model fits or simulations, and should not be read as an independent reproduction of every result in the manuscript.

## Reproduce the input verification

From the repository root, using Python 3.11 or later with pandas and NumPy installed:

```sh
python reproducibility/recover_owid_inputs.py
```

The script downloads the commit-pinned OWID CSV, checks its SHA-256 hash before processing, reconstructs the weekly inputs using data-preparation logic from original notebook cells 17–19 and 221–222, and compares them with archived reference data.

To verify a previously downloaded copy, use `--source /path/to/owid-covid-data.csv`. Outputs are written to `recovered_owid/` by default, or to the directory provided through `--output`.

Reference CSVs were extracted unchanged from `Paper2_spatial_kernel_extension_all_outputs.zip` supplied with the analysis. The codebook was recovered from the same OWID commit.

## Source and archive integrity

- OWID source repository: https://github.com/owid/covid-19-data
- Historical source directory: https://github.com/owid/covid-19-data/tree/f0d53320b19703cf565940d8269181a8423d7032/public/data
- OWID licensing and underlying-provider terms: https://github.com/owid/covid-19-data/blob/f0d53320b19703cf565940d8269181a8423d7032/README.md#license

The original code/results snapshot and its integrity manifest remain unchanged. This directory is a separately documented addition describing the analytical-input verification.
