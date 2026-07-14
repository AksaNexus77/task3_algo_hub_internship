# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it
privately rather than opening a public issue. Email the maintainer at
**akbaralillc02@gmail.com** with:

- A description of the vulnerability
- Steps to reproduce
- Potential impact

You should expect an initial response within a few days. This is a personal
educational project (not a production telecom system), so please treat
findings accordingly — no real customer data is involved.

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.x     | ✅ |

## Security Practices in This Project

- No secrets are hardcoded; all configuration is loaded via environment
  variables (`.env`, never committed — see `.gitignore`).
- Input validation is enforced at the API boundary via Pydantic models with
  explicit bounds on every field (e.g. satisfaction score 0–10).
- Dependencies are pinned to specific versions in `requirements.txt` to avoid
  unexpected supply-chain drift.
- The FastAPI service does not execute arbitrary user-supplied code or
  queries; all inputs are typed and range-checked before reaching the model.
- Exceptions during prediction are caught, logged server-side, and returned
  to the client as generic 400 errors — internal stack traces are never
  exposed in API responses.

## Known Limitations

This project uses **synthetic training data** and is intended for
educational/portfolio purposes. It should not be used to make real customer
retention decisions without proper validation against real usage and billing
data.
