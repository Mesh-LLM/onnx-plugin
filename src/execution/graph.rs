//! Exact input-shape specialization with a bounded per-graph session cache.

use std::{
    collections::{BTreeMap, VecDeque},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ort::{
    session::{Session, SessionInputs, SessionOutputs},
    value::{Outlet, ValueType},
};

use super::{Device, SessionOptions};

const MAX_SHAPES: usize = 32;
type Dimensions = Vec<(String, i64)>;

pub(crate) struct Graph {
    prototype: Session,
    options: SessionOptions,
    path: PathBuf,
    specialized: VecDeque<(Dimensions, Session)>,
}

impl Graph {
    pub(super) fn load(options: &SessionOptions, path: &Path) -> Result<Self> {
        options.validate()?;
        let path = path.to_owned();
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        let path = {
            let recognizer = matches!(
                path.file_stem().and_then(|p| p.to_str()),
                Some("rec" | "rec_cjk" | "rec_rtl" | "rec_world")
            );
            if options.accelerates(&path) || recognizer {
                let precision = if options.accelerates(&path) {
                    super::prepare::Precision::Fp16
                } else {
                    super::prepare::Precision::Fp32
                };
                super::prepare::prepare(&path, precision)?
            } else {
                path
            }
        };
        let prototype_options = if options.accelerates(&path) {
            SessionOptions {
                device: Device::Cpu,
                diagnostics: None,
                ..options.clone()
            }
        } else {
            options.clone()
        };
        Ok(Self {
            prototype: prototype_options.build_session(&path, &[])?,
            options: options.clone(),
            path: path.to_owned(),
            specialized: VecDeque::new(),
        })
    }

    pub(crate) fn inputs(&self) -> &[Outlet] {
        self.prototype.inputs()
    }

    pub(crate) fn run<'s, 'i, 'v: 'i, const N: usize>(
        &'s mut self,
        values: impl Into<SessionInputs<'i, 'v, N>>,
    ) -> Result<SessionOutputs<'s>> {
        let values = values.into();
        if !self.options.accelerates(&self.path) {
            return Ok(self.prototype.run(values)?);
        }
        let dimensions = self.dimensions(&values)?;
        if let Some(index) = self
            .specialized
            .iter()
            .position(|(shape, _)| *shape == dimensions)
        {
            let entry = self
                .specialized
                .remove(index)
                .context("specialized session disappeared")?;
            self.specialized.push_back(entry);
        } else {
            let session = self.options.build_session(&self.path, &dimensions)?;
            if self.specialized.len() == MAX_SHAPES {
                self.specialized.pop_front();
            }
            self.specialized.push_back((dimensions, session));
        }
        Ok(self
            .specialized
            .back_mut()
            .context("specialized session missing")?
            .1
            .run(values)?)
    }

    fn dimensions<const N: usize>(&self, values: &SessionInputs<'_, '_, N>) -> Result<Dimensions> {
        let mut dimensions = BTreeMap::new();
        for (index, input) in self.prototype.inputs().iter().enumerate() {
            let value = match values {
                SessionInputs::ValueMap(entries) => entries
                    .iter()
                    .find(|(name, _)| name.as_ref() == input.name())
                    .map(|(_, value)| value),
                SessionInputs::ValueArray(entries) => entries.get(index),
                SessionInputs::ValueSlice(entries) => entries.get(index),
            }
            .with_context(|| format!("missing graph input {}", input.name()))?;
            let ValueType::Tensor {
                shape,
                dimension_symbols,
                ..
            } = input.dtype()
            else {
                anyhow::bail!("ANE specialization requires tensor inputs")
            };
            let actual = value
                .dtype()
                .tensor_shape()
                .context("input is not a tensor")?;
            ensure!(shape.len() == actual.len(), "input rank changed");
            for (index, (&expected, &size)) in shape.iter().zip(actual.iter()).enumerate() {
                if expected >= 0 {
                    ensure!(expected == size, "fixed input dimension changed");
                } else {
                    let name = &dimension_symbols[index];
                    ensure!(
                        !name.is_empty() && size > 0,
                        "ANE specialization needs named positive dimensions"
                    );
                    if let Some(previous) = dimensions.insert(name.clone(), size) {
                        ensure!(
                            previous == size,
                            "inconsistent symbolic input dimension {name}"
                        );
                    }
                }
            }
        }
        Ok(dimensions.into_iter().collect())
    }
}
