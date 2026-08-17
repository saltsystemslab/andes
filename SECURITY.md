# Security Policy

## Supported Versions

Andes is a research library under active development. Security fixes are applied
to the latest `main` and the most recent tagged release only.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security-sensitive reports.

Instead, report privately via GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
("Report a vulnerability" under the repository's **Security** tab), or email the
maintainers at:

`mccoy.hu@northeastern.edu`

Please include a description, reproduction steps, and the affected commit/tag.
We aim to acknowledge reports within a few business days.

## Scope note

Andes is a GPU compute library, not a network- or privilege-boundary-facing
component. Note that several bounds checks are compiled out in Release builds by
design (see [docs/concepts/memory-safety.md](docs/concepts/memory-safety.md));
misuse such as under-provisioning executor queues can corrupt device memory.
Build with `-DANDES_DEBUG=ON`, `-DANDES_POISON=ON`, or `-DANDES_TRACK_ALLOCS=ON`
when investigating suspected memory-safety issues.
