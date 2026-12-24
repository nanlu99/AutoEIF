# Security policy

## Supported versions

Security fixes are made for the latest release only.

## Reporting a vulnerability

Please report a vulnerability privately through GitHub's private security advisories: open the repository's
**Security** tab and choose **Report a vulnerability**
(<https://github.com/nanlu99/AutoEIF/security/advisories/new>). Please do not open a public issue for it.

Include the version, the command or input that triggers the problem, and what you expected. Reports about the
trust boundary are in scope, in particular anything that lets a candidate obtain a positive verdict without every
required check passing, anything that lets model output or an input file run code outside the documented sandbox, and
anything that leaks credentials into reports or bundles. The trusted boundary, the anti-self-certification rules and the input-safety limits are described in
[docs/security-and-trust.md](docs/security-and-trust.md).
