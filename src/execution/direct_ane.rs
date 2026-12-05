//! Synchronous native ANE program dispatch with fixed FP16 ports.

use std::{
    collections::BTreeSet,
    ffi::{CString, c_char, c_int, c_void},
    fs,
    path::Path,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use super::Device;
use anyhow::{Context, Result, ensure};
use libloading::Library;

mod onnx_export;

const ANE_ONLY: u64 = 4;
const CPU_ONLY: u64 = 1;
// The shim initializes global Espresso symbols on its first compile.
static COMPILE: Mutex<()> = Mutex::new(());

type Compile = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    u64,
    *const *const c_char,
    *const usize,
    usize,
    *const *const c_char,
    *const usize,
    usize,
) -> *mut c_void;
type WritePort = unsafe extern "C" fn(*mut c_void, *const c_char, *const u16, usize) -> c_int;
type ReadPort = unsafe extern "C" fn(*mut c_void, *const c_char, *mut u16, usize) -> c_int;
type Execute = unsafe extern "C" fn(*mut c_void) -> c_int;
type Release = unsafe extern "C" fn(*mut c_void);

struct Dispatch {
    _library: Option<Library>,
    compile: Compile,
    write: WritePort,
    read: ReadPort,
    execute: Execute,
    release: Release,
}

pub struct Backend {
    dispatch: Arc<Dispatch>,
    export_device: Device,
}

impl Backend {
    /// Use the dispatch component built into the Apple Silicon plugin.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn bundled() -> Self {
        use bundled::*;

        Self {
            dispatch: Arc::new(Dispatch {
                _library: None,
                compile: ane_e5rt_program_compile,
                write: ane_e5rt_program_set_input_fp16,
                read: ane_e5rt_program_get_output_fp16,
                execute: ane_e5rt_program_execute,
                release: ane_e5rt_program_release,
            }),
            export_device: Device::Ane,
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) fn with_cpu_export(mut self) -> Self {
        self.export_device = Device::Cpu;
        self
    }

    /// Load the fixed native dispatch ABI from a trusted plugin component.
    ///
    /// # Safety
    ///
    /// The supplied library must be trusted native code and implement the
    /// declared dispatch signatures and ownership conventions.
    pub unsafe fn load(path: &Path) -> Result<Self> {
        let path = path
            .canonicalize()
            .context("locate native ANE dispatch library")?;
        // SAFETY: the caller vouches for the library and its constructors.
        let library = unsafe { Library::new(path) }.context("load native ANE dispatch library")?;
        // SAFETY: the named symbols and their C signatures are guaranteed by
        // the caller. The library is retained with the copied function pointers.
        let dispatch = unsafe {
            Dispatch {
                compile: *library.get(b"ane_e5rt_program_compile\0")?,
                write: *library.get(b"ane_e5rt_program_set_input_fp16\0")?,
                read: *library.get(b"ane_e5rt_program_get_output_fp16\0")?,
                execute: *library.get(b"ane_e5rt_program_execute\0")?,
                release: *library.get(b"ane_e5rt_program_release\0")?,
                _library: Some(library),
            }
        };
        Ok(Self {
            dispatch: Arc::new(dispatch),
            export_device: Device::Ane,
        })
    }

    /// Compile a private graph emitted by the plugin compiler.
    ///
    /// # Safety
    ///
    /// The MIL and associated weights must come from the trusted compiler.
    /// Both port lists must match its complete FP16 input/output signature,
    /// including the exact number of elements at every port.
    pub unsafe fn compile(
        &self,
        mil: &Path,
        cache: &Path,
        inputs: Vec<Port>,
        outputs: Vec<Port>,
    ) -> Result<Program> {
        // SAFETY: the caller supplies the trusted program and exact port sizes.
        unsafe { self.compile_on(mil, cache, inputs, outputs, ANE_ONLY) }
    }

    /// Compile a CPU-only program with ports measured in 16-bit storage words.
    ///
    /// # Safety
    ///
    /// The MIL and weights must come from the trusted local compiler. The exact
    /// byte length of each mixed-type tensor must be reflected in the port list.
    pub(crate) unsafe fn compile_cpu_words(
        &self,
        mil: &Path,
        cache: &Path,
        inputs: Vec<Port>,
        outputs: Vec<Port>,
    ) -> Result<Program> {
        // SAFETY: the caller supplies the trusted program and exact port sizes.
        unsafe { self.compile_on(mil, cache, inputs, outputs, CPU_ONLY) }
    }

    /// # Safety
    ///
    /// All input and output sizes must match the complete trusted MIL signature.
    unsafe fn compile_on(
        &self,
        mil: &Path,
        cache: &Path,
        inputs: Vec<Port>,
        outputs: Vec<Port>,
        device_mask: u64,
    ) -> Result<Program> {
        let mil = mil.canonicalize().context("locate native ANE program")?;
        ensure!(mil.is_file(), "native ANE program is not a file");
        fs::create_dir_all(cache).context("create native ANE compiler cache")?;
        let cache = cache
            .canonicalize()
            .context("locate native ANE compiler cache")?;
        let mil = CString::new(mil.as_os_str().as_encoded_bytes())?;
        let cache = CString::new(cache.as_os_str().as_encoded_bytes())?;
        let (input_names, input_bytes) = descriptors(&inputs)?;
        let (output_names, output_bytes) = descriptors(&outputs)?;
        let _guard = COMPILE
            .lock()
            .map_err(|_| anyhow::anyhow!("ANE compiler lock was poisoned"))?;
        // SAFETY: owned C strings and descriptor arrays remain live throughout
        // compile. Their lengths match the declared counts, and the caller
        // verifies that the byte counts describe the compiled MIL ports.
        let handle = unsafe {
            (self.dispatch.compile)(
                mil.as_ptr(),
                cache.as_ptr(),
                device_mask,
                input_names.as_ptr(),
                input_bytes.as_ptr(),
                input_names.len(),
                output_names.as_ptr(),
                output_bytes.as_ptr(),
                output_names.len(),
            )
        };
        let handle = NonNull::new(handle).context("native compiler rejected the program")?;
        let buffers = outputs.iter().map(|port| vec![0; port.elements]).collect();
        Ok(Program {
            dispatch: Arc::clone(&self.dispatch),
            handle,
            inputs,
            outputs,
            buffers,
            _export: None,
        })
    }
}

#[cfg(target_arch = "aarch64")]
mod bundled {
    use super::*;

    // SAFETY: these signatures match the vendored C entry points. Programs
    // own the opaque pointers and enforce their exact buffer sizes.
    unsafe extern "C" {
        pub(super) fn ane_e5rt_program_compile(
            mil: *const c_char,
            cache: *const c_char,
            device_mask: u64,
            input_names: *const *const c_char,
            input_bytes: *const usize,
            input_count: usize,
            output_names: *const *const c_char,
            output_bytes: *const usize,
            output_count: usize,
        ) -> *mut c_void;
        pub(super) fn ane_e5rt_program_set_input_fp16(
            program: *mut c_void,
            port: *const c_char,
            data: *const u16,
            count: usize,
        ) -> c_int;
        pub(super) fn ane_e5rt_program_get_output_fp16(
            program: *mut c_void,
            port: *const c_char,
            data: *mut u16,
            count: usize,
        ) -> c_int;
        pub(super) fn ane_e5rt_program_input_buffer(
            program: *mut c_void,
            port_name: *const c_char,
            data: *mut *mut c_void,
            size: *mut usize,
        ) -> c_int;
        #[cfg(target_arch = "aarch64")]
        pub(super) fn ane_e5rt_program_output_buffer(
            program: *mut c_void,
            port_name: *const c_char,
            data: *mut *mut c_void,
            size: *mut usize,
        ) -> c_int;
        pub(super) fn ane_e5rt_program_execute(program: *mut c_void) -> c_int;
        pub(super) fn ane_e5rt_program_release(program: *mut c_void);
    }
}

pub struct Port {
    name: CString,
    elements: usize,
}

impl Port {
    pub fn new(name: &str, elements: usize) -> Result<Self> {
        ensure!(
            !name.is_empty() && elements > 0,
            "invalid native ANE tensor port"
        );
        Ok(Self {
            name: CString::new(name)?,
            elements,
        })
    }
}

fn descriptors(ports: &[Port]) -> Result<(Vec<*const c_char>, Vec<usize>)> {
    ensure!(
        !ports.is_empty(),
        "native ANE program has an empty port signature"
    );
    let mut unique = BTreeSet::new();
    let mut names = Vec::with_capacity(ports.len());
    let mut sizes = Vec::with_capacity(ports.len());
    for port in ports {
        ensure!(
            unique.insert(port.name.as_c_str()),
            "duplicate native ANE port"
        );
        names.push(port.name.as_ptr());
        sizes.push(
            port.elements
                .checked_mul(size_of::<u16>())
                .context("native ANE port too large")?,
        );
    }
    Ok((names, sizes))
}

pub struct Program {
    dispatch: Arc<Dispatch>,
    handle: NonNull<c_void>,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    buffers: Vec<Vec<u16>>,
    _export: Option<tempfile::TempDir>,
}

pub(super) enum Outputs<'a> {
    Buffered(&'a [Vec<u16>]),
    #[cfg(target_arch = "aarch64")]
    Resident(&'a Program),
}

impl Outputs<'_> {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Buffered(buffers) => buffers.len(),
            #[cfg(target_arch = "aarch64")]
            Self::Resident(program) => program.outputs.len(),
        }
    }

    pub(super) fn get(&self, index: usize) -> Result<&[u16]> {
        match self {
            Self::Buffered(buffers) => buffers
                .get(index)
                .map(Vec::as_slice)
                .context("missing native output buffer"),
            #[cfg(target_arch = "aarch64")]
            Self::Resident(program) => program.output(index),
        }
    }
}

impl Program {
    pub fn input_names(&self) -> impl Iterator<Item = &std::ffi::CStr> {
        self.inputs.iter().map(|port| port.name.as_c_str())
    }

    pub fn output_names(&self) -> impl Iterator<Item = &std::ffi::CStr> {
        self.outputs.iter().map(|port| port.name.as_c_str())
    }

    /// Dispatch tensor storage words in the compiler's input order. The returned
    /// storage belongs to the program and is rewritten on its next execution.
    pub fn run(&mut self, values: &[&[u16]]) -> Result<&[Vec<u16>]> {
        self.bind_inputs(values)?;
        self.execute_bound()
    }

    pub(super) fn run_with_outputs(
        &mut self,
        values: &[&[u16]],
        use_resident: bool,
    ) -> Result<Outputs<'_>> {
        self.bind_inputs(values)?;
        self.execute_with_outputs(use_resident)
    }

    pub(super) fn execute_with_outputs(&mut self, use_resident: bool) -> Result<Outputs<'_>> {
        #[cfg(target_arch = "aarch64")]
        if use_resident && self.dispatch._library.is_none() {
            self.execute()?;
            return Ok(Outputs::Resident(self));
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = use_resident;
        self.execute_bound().map(Outputs::Buffered)
    }

    fn bind_inputs(&mut self, values: &[&[u16]]) -> Result<()> {
        ensure!(
            values.len() == self.inputs.len()
                && self
                    .inputs
                    .iter()
                    .zip(values)
                    .all(|(port, input)| port.elements == input.len()),
            "native ANE inputs do not match the compiled signature"
        );
        for (port, input) in self.inputs.iter().zip(values) {
            // SAFETY: the live handle uniquely owns this program. The validated
            // input slice is readable for exactly the compiled element count.
            let rc = unsafe {
                (self.dispatch.write)(
                    self.handle.as_ptr(),
                    port.name.as_ptr(),
                    input.as_ptr(),
                    input.len(),
                )
            };
            check(rc, "bind native ANE input")?;
        }
        Ok(())
    }

    #[cfg(target_arch = "aarch64")]
    fn output(&self, index: usize) -> Result<&[u16]> {
        let port = self
            .outputs
            .get(index)
            .context("invalid resident ANE output index")?;
        let mut data = std::ptr::null_mut();
        let mut bytes = 0;
        // SAFETY: The bundled ABI exposes the live program's buffer for this
        // named port. Dispatch has already completed synchronously.
        let rc = unsafe {
            bundled::ane_e5rt_program_output_buffer(
                self.handle.as_ptr(),
                port.name.as_ptr(),
                &mut data,
                &mut bytes,
            )
        };
        check(rc, "access resident ANE output")?;
        ensure!(
            !data.is_null()
                && data.cast::<u16>().is_aligned()
                && bytes
                    >= port
                        .elements
                        .checked_mul(size_of::<u16>())
                        .context("oversized ANE output")?,
            "invalid resident ANE output buffer"
        );
        // SAFETY: The descriptor fits the validated device buffer. The returned
        // borrow prevents another dispatch or release while it is read.
        Ok(unsafe { std::slice::from_raw_parts(data.cast(), port.elements) })
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn input_mut(&mut self, index: usize) -> Result<&mut [u16]> {
        ensure!(
            self.dispatch._library.is_none(),
            "resident ANE binding requires bundled dispatch"
        );
        let port = self
            .inputs
            .get(index)
            .context("invalid resident ANE input index")?;
        let mut data = std::ptr::null_mut();
        let mut bytes = 0;
        // SAFETY: The bundled ABI returns storage owned by the live program.
        // The exclusive borrow prevents another access or dispatch while it is held.
        let rc = unsafe {
            bundled::ane_e5rt_program_input_buffer(
                self.handle.as_ptr(),
                port.name.as_ptr(),
                &mut data,
                &mut bytes,
            )
        };
        check(rc, "access resident ANE input")?;
        ensure!(
            !data.is_null()
                && data.cast::<u16>().is_aligned()
                && bytes
                    >= port
                        .elements
                        .checked_mul(size_of::<u16>())
                        .context("oversized ANE input")?,
            "invalid resident ANE buffer"
        );
        // SAFETY: The ABI and the checked descriptor agree on the live aligned storage.
        Ok(unsafe { std::slice::from_raw_parts_mut(data.cast(), port.elements) })
    }

    fn execute(&mut self) -> Result<()> {
        // SAFETY: input binding succeeded and the handle is live. The mutable
        // borrow prevents access to this instance during synchronous dispatch.
        let rc = unsafe { (self.dispatch.execute)(self.handle.as_ptr()) };
        check(rc, "execute native ANE program")
    }

    pub(super) fn execute_bound(&mut self) -> Result<&[Vec<u16>]> {
        self.execute()?;
        for (port, buffer) in self.outputs.iter().zip(&mut self.buffers) {
            // SAFETY: each buffer is writable for the exact compiled output
            // element count, with the named port and program still live.
            let rc = unsafe {
                (self.dispatch.read)(
                    self.handle.as_ptr(),
                    port.name.as_ptr(),
                    buffer.as_mut_ptr(),
                    buffer.len(),
                )
            };
            check(rc, "read native ANE output")?;
        }
        Ok(&self.buffers)
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: this object alone owns the handle. Its dispatch library is
        // retained until after this call returns.
        unsafe { (self.dispatch.release)(self.handle.as_ptr()) };
    }
}

fn check(code: c_int, message: &'static str) -> Result<()> {
    ensure!(code == 0, "{message} failed with code {code}");
    Ok(())
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use std::fs;

    use half::f16;

    use super::*;

    #[test]
    #[ignore = "requires the Apple Neural Engine runtime"]
    fn resident_output_matches_copied_output() -> Result<()> {
        let scratch = tempfile::tempdir()?;
        let mil = scratch.path().join("model.mil");
        fs::write(
            &mil,
            r#"program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3520.4.1"}, {"coremlc-version", "3520.5.1"}})]
{
    func main<ios18>(tensor<fp16, [1]> input) {
        fp16 one = const()[name = string("one"), val = fp16(0x1p+0)];
        tensor<fp16, [1]> out = add(x = input, y = one)[name = string("out")];
    } -> (out);
}
"#,
        )?;
        let backend = Backend::bundled();
        // SAFETY: the MIL above declares one FP16 element on each named port.
        let mut program = unsafe {
            backend.compile(
                &mil,
                &scratch.path().join("cache"),
                vec![Port::new("input", 1)?],
                vec![Port::new("out", 1)?],
            )?
        };
        for value in [0.0, 3.0, 7.0, 12.0] {
            let input = [f16::from_f32(value).to_bits()];
            let copied = program.run(&[&input])?[0][0];
            let output = program.run_with_outputs(&[&input], true)?;
            assert!(matches!(output, Outputs::Resident(_)));
            assert_eq!(output.len(), 1);
            assert_eq!(output.get(0)?, &[copied]);
            assert_eq!(f16::from_bits(copied).to_f32(), value + 1.0);
            assert!(output.get(1).is_err());
        }
        Ok(())
    }
}
