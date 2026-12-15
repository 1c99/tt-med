# Changelog

All notable changes to tt-med are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-15

### Added

- `tt-med preflight`: checks the tt-kmd driver, firmware bundle, visible cards, 1G hugepages, kernel command line,
  tt-metal commit and Python environment against the tested host, and prints PASS, WARN or FAIL with a fix.
- `tt-med list --markdown`: the README model table, rendered from the registry.
- Registry fields `speed` and `gates`, a top-level `validation` switch, and `public_label`, the one source of the
  status label every README shows.
- CI on GitHub Actions (ruff and host tests), `CONTRIBUTING.md`, `SECURITY.md`, this changelog.
- `docs/USAGE.md` and `docs/VALIDATION.md`.

### Changed

- README rewritten as a short landing page; command and flag reference moved to `docs/USAGE.md`.
- After `pip install`, tt-med looks for port clones in the current directory when `TT_MED_PORTS_ROOT` is unset.
- `tt-med list` and `tt-med info` print the public status label and the speed cell. Parity verdicts, gaps and the
  headline numbers appear only once the registry's `validation` switch is `published`.
- The CellGemma speed cell is in ms per token, as in its port README.
