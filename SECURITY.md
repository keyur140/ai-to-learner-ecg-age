# Security policy

This repository holds research code for a preregistered computational study. It does not run a service and stores no personal data. The ECG data (PTB-XL) are public and de-identified.

## Reporting a problem

Please **do not** open a public issue for a security problem, such as a way the code could run untrusted content, leak a token, or let changed outputs pass `verify`. Instead, use GitHub's private **Report a vulnerability** button on the [Security tab](../../security). You can expect an answer within 7 days.

## What counts as in scope

- `run_study.py`, `src/` and `scripts/`
- The integrity tools: `prereg/LOCK.json`, `SHA256SUMS.txt` in each run, and `PACKAGE_SHA256SUMS.txt`
- Anything that could make a tampered result look verified

## Supported versions

Only the latest release is supported. The locked version used for the confirmatory run is **1.0.1**.
