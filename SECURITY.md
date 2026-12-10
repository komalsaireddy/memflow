# Security policy

The development API binds to `127.0.0.1` by default. It is not production-ready: contexts are held in process memory, owner identifiers are not authentication, and there is no TLS, rate limiting, or persistence policy. Do not expose it to an untrusted network. Report vulnerabilities privately to the repository maintainer before public disclosure.
