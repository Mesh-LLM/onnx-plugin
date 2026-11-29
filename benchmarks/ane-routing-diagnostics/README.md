# Final graph routing diagnostics

Diagnostic runs now write one JSON `*.execution-info` file for every dropped graph. Receipts include attempted calls, requested/resolved backend, numerical retry and subsequent CPU-route counters, and source/preparation identities. Ordinary inference performs no receipt file writes.

| Local validation | Result |
|---|---|
| Default test suite | PASS |
| Core ML test suite | PASS |
| Default all-target clippy, warnings denied | PASS |
| Core ML all-target clippy, warnings denied | PASS |
| Real Core ML immutable-original recovery and final routing file | PASS |
| Default plugin build | PASS |

The routing tests retain named, owned and borrowed inputs, verify final counter persistence after graph drop, and verify existing receipt bytes cannot be overwritten. These checks do not establish model task accuracy, performance or physical ANE placement. Successful final qualification also requires bound complete-task counters and separate operator/hardware evidence.

Logs are exact gzip-compressed command output. The manifest pins the tested source files and stored/decompressed log bytes.
