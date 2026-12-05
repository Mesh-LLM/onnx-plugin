//! Explicit standard CPU provider registration, independent of auto-device policy.

use ort::{
    AsPointer,
    session::{Session, builder::SessionBuilder},
};

unsafe extern "system" {
    // Public cpu_provider_factory.h API; absent from ort-sys rc12's bindings.
    fn OrtSessionOptionsAppendExecutionProvider_CPU(
        options: *mut ort::sys::OrtSessionOptions,
        use_arena: std::ffi::c_int,
    ) -> ort::sys::OrtStatusPtr;
}

fn require_same_api<T>(linked: *const T, active: *const T) -> Result<(), &'static str> {
    if linked.is_null() || active.is_null() {
        return Err(
            "Explicit CPU registration requires a non-null directly linked and active ONNX Runtime API",
        );
    }
    if !std::ptr::eq(linked, active) {
        return Err(
            "Explicit CPU registration does not support a custom, copied or differently loaded ONNX Runtime API table",
        );
    }
    Ok(())
}

fn verify_api_instance() -> ort::Result<()> {
    // SAFETY: use the existing public ort-sys entry point and its versioned
    // getter only. The directly linked library owns both returned tables for
    // its lifetime. A null base is never dereferenced; an unsupported API may
    // return null and is rejected. No session options or status is passed to
    // the CPU factory until the active API table has the same exact address.
    let linked = unsafe {
        let base = ort::sys::OrtGetApiBase();
        if base.is_null() {
            std::ptr::null()
        } else {
            ((*base).GetApi)(ort::sys::ORT_API_VERSION)
        }
    };
    if linked.is_null() {
        return Err(ort::Error::new(
            "Explicit CPU registration cannot obtain the directly linked ONNX Runtime API version",
        ));
    }
    require_same_api(linked, ort::api()).map_err(ort::Error::new)
}

/// Create fresh session options containing the standard CPU factory only.
///
/// This also excludes providers inherited from the application's ORT environment.
/// `ort` rc12's `CPU` builder only changes arena allocation; it does not append a
/// provider factory or override the wrapper's automatic selection policy.
/// Kept public for benchmark references, not a new user configuration surface.
#[doc(hidden)]
pub fn cpu_session_builder() -> ort::Result<SessionBuilder> {
    verify_api_instance()?;
    let mut builder = Session::builder()?
        .with_no_environment_execution_providers()
        .map_err(ort::Error::<()>::from)?
        .with_execution_providers([ort::ep::CPU::default()
            .with_arena_allocator(true)
            .build()
            .error_on_failure()])
        .map_err(ort::Error::<()>::from)?;
    // SAFETY: this is a fresh owned SessionBuilder, with no accelerator factory.
    // Its live options pointer remains owned for the entire synchronous public
    // factory call. The standard factory copies its configuration and does not
    // consume the options. Arena=1 matches the standard CPU default. The returned
    // status comes from this ORT library; result_from_status takes ownership and
    // releases it exactly once, including on the error path.
    unsafe {
        ort::Error::result_from_status(OrtSessionOptionsAppendExecutionProvider_CPU(
            builder.ptr_mut(),
            1,
        ))?;
    }
    Ok(builder)
}

#[cfg(test)]
mod api_identity_tests {
    const CHILD: &str = "execution::cpu::api_identity_tests::copied_api_table_child";
    const ACK: &str = "strict_cpu_copied_api_rejected";

    #[test]
    fn copied_api_is_rejected_in_a_fresh_process() {
        // Inherit the selected runtime/link environment, including the dynamic
        // package's DYLD_LIBRARY_PATH. The child shares this test executable
        // and never poisons the parent process's global ORT API.
        let output = std::process::Command::new(
            std::env::current_exe().expect("locate current test executable"),
        )
        .args(["--exact", CHILD, "--ignored", "--nocapture"])
        .output()
        .expect("launch isolated copied-API guard test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprintln!("strict_cpu_api_child_stdout:\n{stdout}");
        eprintln!("strict_cpu_api_child_stderr:\n{stderr}");
        assert!(
            output.status.success(),
            "copied-API child failed: {}",
            output.status
        );
        assert!(
            stdout.contains("running 1 test")
                && stdout.contains(CHILD)
                && stdout.contains("test result: ok. 1 passed; 0 failed;"),
            "child must actually execute and pass the exact test: {stdout}"
        );
        assert!(
            stderr.contains(ACK),
            "child guard-rejection acknowledgment missing: {stderr}"
        );
    }

    #[test]
    #[ignore = "run only in the parent test's fresh exact-test subprocess"]
    fn copied_api_table_child() {
        // No ort API call occurs before installing the copied table. Existing
        // public ort-sys getters do not initialize ort's Rust OnceLock.
        // SAFETY: the directly linked standard library owns its base and API
        // tables. Both are checked nonnull before dereference; OrtApi's Clone
        // copies the valid public function table without moving from it.
        let copied = unsafe {
            let base = ort::sys::OrtGetApiBase();
            assert!(!base.is_null(), "directly linked OrtGetApiBase is null");
            let linked = ((*base).GetApi)(ort::sys::ORT_API_VERSION);
            assert!(!linked.is_null(), "directly linked requested API is null");
            (&*linked).clone()
        };
        assert!(
            ort::set_api(copied),
            "fresh child must install the copied table before any ort API initialization"
        );
        match super::cpu_session_builder() {
            Ok(_) => panic!("CPU builder accepted a copied active API table"),
            Err(error) => {
                assert!(
                    error
                        .message()
                        .contains("custom, copied or differently loaded"),
                    "wrong rejection error: {error}"
                );
                eprintln!("{ACK}");
            }
        }
    }
}

#[cfg(all(test, feature = "coreml", target_os = "macos"))]
mod tests;
