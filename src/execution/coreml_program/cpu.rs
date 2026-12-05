//! Fixed-shape CPU-only Core ML dispatch with reusable private input storage.

use std::{cell::Cell, ffi::c_void, mem::size_of_val, path::Path, ptr::NonNull};

use anyhow::{Context, Result, ensure};
use block2::StackBlock;
use objc2::{
    AnyThread,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, ProtocolObject},
};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLModel, MLModelConfiguration,
    MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

#[cfg(test)]
mod tests;

type DataType = MLMultiArrayDataType;

pub enum Input<'a> {
    Fp16(&'a [u16]),
    Fp32(&'a [f32]),
    I32(&'a [i32]),
    /// Row-major [1, heads, length, channels] zero-padded on the length axis.
    PaddedCache {
        values: &'a [u16],
        length: usize,
    },
}

pub struct Port<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub data_type: DataType,
}

struct InputPort {
    array: Retained<MLMultiArray>,
    shape: Box<[usize]>,
    count: usize,
    data_type: DataType,
}

pub struct Program {
    model: Retained<MLModel>,
    provider: Retained<MLDictionaryFeatureProvider>,
    inputs: Vec<InputPort>,
}

impl Program {
    pub fn load(path: &Path, ports: &[Port<'_>]) -> Result<Self> {
        let path = path
            .canonicalize()
            .context("locate compiled Core ML model")?;
        ensure!(path.is_dir() && path.extension().is_some_and(|ext| ext == "mlmodelc"));
        let path = path
            .to_str()
            .context("compiled Core ML path must be UTF-8")?;
        autoreleasepool(|_| {
            let url = NSURL::fileURLWithPath_isDirectory(&NSString::from_str(path), true);
            // SAFETY: Core ML receives a live file URL and an owned, unshared configuration.
            let model = unsafe {
                let config = MLModelConfiguration::new();
                config.setComputeUnits(MLComputeUnits::CPUOnly);
                MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
            }
            .map_err(coreml_error)
            .context("load compiled Core ML CPU model")?;
            let inputs = ports
                .iter()
                .map(InputPort::allocate)
                .collect::<Result<Vec<_>>>()?;
            let names: Vec<_> = ports
                .iter()
                .map(|port| NSString::from_str(port.name))
                .collect();
            let names: Vec<_> = names.iter().map(|name| &**name).collect();
            let arrays: Vec<Retained<AnyObject>> = inputs
                .iter()
                .map(|port| port.array.clone().into_super().into_super())
                .collect();
            let dictionary = NSDictionary::from_retained_objects(&names, &arrays);
            ensure!(
                dictionary.count() == inputs.len(),
                "duplicate Core ML input name"
            );
            // SAFETY: The dictionary contains NSString keys and live MLMultiArray objects.
            let provider = unsafe {
                MLDictionaryFeatureProvider::initWithDictionary_error(
                    MLDictionaryFeatureProvider::alloc(),
                    &dictionary,
                )
            }
            .map_err(coreml_error)?;
            Ok(Self {
                model,
                provider,
                inputs,
            })
        })
    }

    pub fn predict_i32(
        &mut self,
        inputs: &[Input<'_>],
        outputs: &mut [(&NSString, &mut [i32])],
    ) -> Result<()> {
        ensure!(
            inputs.len() == self.inputs.len(),
            "incorrect Core ML input count"
        );
        autoreleasepool(|_| {
            for (port, input) in self.inputs.iter_mut().zip(inputs) {
                port.write(input)?;
            }
            // SAFETY: The provider retains the arrays and every input was initialized above.
            // Prediction is synchronous and this call has exclusive access to input storage.
            let result = unsafe {
                self.model
                    .predictionFromFeatures_error(ProtocolObject::from_ref(&*self.provider))
            }
            .map_err(coreml_error)
            .context("run Core ML CPU prediction")?;
            for (name, values) in outputs {
                // SAFETY: The feature provider and name remain live. A feature of a
                // different type yields no multi-array.
                let array = unsafe {
                    result
                        .featureValueForName(name)
                        .and_then(|value| value.multiArrayValue())
                }
                .with_context(|| format!("missing Core ML output {name}"))?;
                read_i32(&array, values).with_context(|| format!("read Core ML output {name}"))?;
            }
            Ok(())
        })
    }
}

impl InputPort {
    fn allocate(port: &Port<'_>) -> Result<Self> {
        let count = port
            .shape
            .iter()
            .try_fold(1usize, |count, &dimension| count.checked_mul(dimension))
            .context("Core ML input size overflow")?;
        ensure!(!port.shape.is_empty() && count > 0, "empty Core ML input");
        ensure!(matches!(
            port.data_type,
            DataType::Float16 | DataType::Float32 | DataType::Int32
        ));
        let dimensions: Vec<_> = port
            .shape
            .iter()
            .map(|&dimension| Ok(NSNumber::numberWithInteger(isize::try_from(dimension)?)))
            .collect::<Result<_>>()?;
        let shape = NSArray::from_retained_slice(&dimensions);
        // SAFETY: Shape is a nonempty array of positive NSNumber dimensions and
        // the dtype is one of Core ML's supported built-in scalar types.
        let array = unsafe {
            MLMultiArray::initWithShape_dataType_error(
                MLMultiArray::alloc(),
                &shape,
                port.data_type,
            )
        }
        .map_err(coreml_error)
        .with_context(|| format!("allocate Core ML input {}", port.name))?;
        Ok(Self {
            array,
            shape: port.shape.into(),
            count,
            data_type: port.data_type,
        })
    }

    fn write(&mut self, input: &Input<'_>) -> Result<()> {
        let (data_type, length) = match input {
            Input::Fp16(values) => (DataType::Float16, values.len()),
            Input::Fp32(values) => (DataType::Float32, values.len()),
            Input::I32(values) => (DataType::Int32, values.len()),
            Input::PaddedCache { values, length } => {
                let [1, heads, capacity, channels] = *self.shape else {
                    anyhow::bail!("Core ML cache port is not [1, heads, capacity, channels]");
                };
                ensure!(
                    *length <= capacity && values.len() == heads * length * channels,
                    "incorrect Core ML cache length"
                );
                (DataType::Float16, self.count)
            }
        };
        ensure!(
            self.data_type == data_type && self.count == length,
            "incorrect Core ML input type or size"
        );
        let element_bytes = if data_type == DataType::Float16 { 2 } else { 4 };
        let required = self
            .count
            .checked_mul(element_bytes)
            .context("Core ML input buffer size overflow")?;
        let copied = Cell::new(false);
        let write = StackBlock::new(
            |ptr: NonNull<c_void>, size: isize, strides: NonNull<NSArray<NSNumber>>| {
                // SAFETY: The handler borrows Core ML's strides for this synchronous invocation.
                let strides = unsafe { strides.as_ref() };
                if !contains(size, required) || !is_contiguous(&self.shape, strides) {
                    return;
                }
                // SAFETY: Core ML grants this handler exclusive access to the buffer.
                // The checked contiguous layout and byte count cover each write.
                // Byte operations also support buffers with arbitrary alignment.
                unsafe {
                    let destination = ptr.cast::<u8>().as_ptr();
                    match input {
                        Input::Fp16(values) => copy_to(values, destination),
                        Input::Fp32(values) => copy_to(values, destination),
                        Input::I32(values) => copy_to(values, destination),
                        Input::PaddedCache { values, length } => {
                            let [1, heads, capacity, channels] = *self.shape else {
                                unreachable!()
                            };
                            let used = length * channels;
                            let stride = capacity * channels * element_bytes;
                            let used_bytes = used * element_bytes;
                            for head in 0..heads {
                                let row = destination.add(head * stride);
                                copy_to(&values[head * used..(head + 1) * used], row);
                                row.add(used_bytes).write_bytes(0, stride - used_bytes);
                            }
                        }
                    }
                }
                copied.set(true);
            },
        );
        // SAFETY: The callback handles the borrowed buffer and never retains its pointers.
        unsafe { self.array.getMutableBytesWithHandler(&write) };
        ensure!(
            copied.get(),
            "Core ML input storage is too small or noncontiguous"
        );
        Ok(())
    }
}

/// The destination must be writable for `size_of_val(values)` bytes and disjoint.
unsafe fn copy_to<T>(values: &[T], destination: *mut u8) {
    // SAFETY: The caller supplies a sufficiently large, disjoint destination.
    unsafe {
        values
            .as_ptr()
            .cast::<u8>()
            .copy_to_nonoverlapping(destination, size_of_val(values))
    };
}

fn read_i32(array: &MLMultiArray, values: &mut [i32]) -> Result<()> {
    // SAFETY: Metadata belongs to a live model output and is retained for this read.
    let (data_type, shape, strides, count) = unsafe {
        (
            array.dataType(),
            array.shape(),
            array.strides(),
            array.count(),
        )
    };
    ensure!(
        data_type == DataType::Int32
            && shape.count() == 1
            && strides.count() == 1
            && usize::try_from(count)? == values.len()
            && (count == 1 || strides.objectAtIndex(0).integerValue() == 1),
        "incorrect Core ML integer output layout"
    );
    let destination = values.as_mut_ptr().cast::<u8>();
    let required = size_of_val(values);
    let copied = Cell::new(false);
    let read = StackBlock::new(|ptr: NonNull<c_void>, size| {
        if contains(size, required) {
            // SAFETY: The synchronous callback borrows a readable buffer at least this
            // large and the output slice is owned by the caller, disjoint from it.
            unsafe {
                ptr.cast::<u8>()
                    .as_ptr()
                    .copy_to_nonoverlapping(destination, required)
            };
            copied.set(true);
        }
    });
    // SAFETY: The callback uses the buffer only before the block returns.
    unsafe { array.getBytesWithHandler(&read) };
    ensure!(copied.get(), "Core ML output storage is too small");
    Ok(())
}

fn is_contiguous(shape: &[usize], strides: &NSArray<NSNumber>) -> bool {
    if shape.len() != strides.count() {
        return false;
    }
    let mut expected = 1;
    for (axis, &dimension) in shape.iter().enumerate().rev() {
        if dimension > 1
            && usize::try_from(strides.objectAtIndex(axis).integerValue()) != Ok(expected)
        {
            return false;
        }
        expected *= dimension;
    }
    true
}

fn contains(bytes: isize, required: usize) -> bool {
    usize::try_from(bytes).is_ok_and(|bytes| bytes >= required)
}

fn coreml_error(error: Retained<NSError>) -> anyhow::Error {
    anyhow::anyhow!("{}", error.localizedDescription())
}
