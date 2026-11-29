# CPU policy validation

[validation.json](validation.json) binds the Cargo/Rust payload tested against
the existing static runtime and the separately selected dynamic runtime.
Documentation and this proof record are outside that validated source inventory.

The scope is provider registration, API identity, synthetic numerical/routing
regressions and build/link checks. Whole-task quality and timing use separate
benchmarks. The dynamic package is an experimental validation input; this change
keeps the plugin's runtime dependency and package selection unchanged.

See [the execution-policy notes](../../docs/ane-cpu-policy.md) for the cause,
checks and reproduction commands. Raw test profiles and output snapshots remain
in the local evidence directory recorded by the JSON.
