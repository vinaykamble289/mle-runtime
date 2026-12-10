# Security policy

## Supported versions

| version | supported |
|---|---|
| 3.0.x pre-releases | yes: fixes land in the next pre-release |
| 2.x | **no.** 2.x loads models by unpickling them, which executes code embedded in the file. Do not load untrusted 2.x files. Upgrade to 3.0 |

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's "Report a vulnerability" (security
advisories) on https://github.com/vinaykamble289/mle-runtime. Do not open a public issue.
Include a reproducer, such as a crafted `.mle` file and the command that loads it.

You can expect an acknowledgement within a week. Please allow a fix to be released before
disclosing publicly.

## Scope

In scope:

* memory-safety bugs, crashes or hangs in the native loader or kernels triggered by a
  crafted `.mle` file or crafted inputs;
* any way to make loading a `.mle` file execute code;
* integrity or signature checks that can be bypassed: a modified file accepted as valid, or
  accepted as signed by a trusted key;
* resource exhaustion beyond the configured limits.

Out of scope:

* `mle migrate --trust-pickle` and `mle export --trust-pickle` executing code from a pickle.
  That is the documented, opt-in behaviour of unpickling, and the reason for the flag.
* Models that are valid but give poor predictions.

See [docs/security-model.md](docs/security-model.md) for the threat model.
