use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use objc2::rc::autoreleasepool;
use objc2_core_ml::MLModel;
use objc2_foundation::{NSString, NSURL};

pub(in crate::execution) const ORT_MODEL: &str = "Data/com.microsoft.OnnxRuntime/model.mlmodel";
pub(in crate::execution) const ORT_COMPILED: &str = "compiled_model.mlmodelc";

pub(in crate::execution) fn only_ort_partition(provider: &Path) -> Result<PathBuf> {
    fn visit(directory: &Path, depth: usize, found: &mut Option<PathBuf>) -> Result<()> {
        ensure!(depth <= 6, "unexpected Core ML cache hierarchy");
        if directory.join(ORT_MODEL).is_file() && directory.join(ORT_COMPILED).is_dir() {
            ensure!(found.is_none(), "expected one Core ML partition");
            *found = Some(directory.to_owned());
            return Ok(());
        }
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                visit(&entry.path(), depth + 1, found)?;
            }
        }
        Ok(())
    }
    let mut found = None;
    visit(provider, 0, &mut found)?;
    found.context("Core ML partition missing from provider cache")
}

/// Compile a private model package with the system Core ML framework.
/// The destination must be an unused path in an existing directory.
pub fn compile_package(package: &Path, destination: &Path) -> Result<()> {
    let package = package.canonicalize().context("locate Core ML package")?;
    ensure!(
        package.is_dir() && package.extension().is_some_and(|ext| ext == "mlpackage"),
        "expected a Core ML package directory"
    );
    ensure!(
        !destination.try_exists()?,
        "compiled model destination already exists"
    );
    let path = package
        .to_str()
        .context("Core ML package path must be UTF-8")?;
    let parent = destination
        .parent()
        .context("compiled model has no parent")?;
    let scratch = tempfile::tempdir_in(parent).context("stage compiled Core ML package")?;
    let staged = scratch.path().join("model.mlmodelc");
    autoreleasepool(|_| -> Result<()> {
        let url = NSURL::fileURLWithPath_isDirectory(&NSString::from_str(path), true);
        // SAFETY: `url` retains a file URL backed by an existing package for the
        // duration of this call. The system owns the returned temporary URL.
        #[allow(deprecated)]
        let compiled = unsafe { MLModel::compileModelAtURL_error(&url) }.map_err(|error| {
            anyhow::anyhow!(
                "Core ML package compilation failed: {}",
                error.localizedDescription()
            )
        })?;
        let name = compiled
            .path()
            .context("Core ML returned no compiled package path")?;
        let name = name.to_string();
        let temporary = Path::new(&name);
        ensure!(
            temporary.is_absolute()
                && temporary.is_dir()
                && temporary.extension().is_some_and(|ext| ext == "mlmodelc"),
            "unexpected Core ML compiler output path"
        );
        fs::rename(temporary, &staged).context("move compiled Core ML model into staging")?;
        Ok(())
    })?;
    fs::rename(staged, destination).context("publish compiled Core ML model")?;
    Ok(())
}
