//! Specialize a temporal convolution and attention graph for a guarded uniform tail.

use std::{
    borrow::Cow,
    cmp::{Ordering, Reverse},
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

use anyhow::{Context, Result};
use onnx_protobuf::{
    AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, TensorShapeProto, TypeProto,
    ValueInfoProto,
    attribute_proto::AttributeType,
    tensor_proto::DataLocation,
    tensor_shape_proto::{Dimension, dimension},
    type_proto,
};
use protobuf::{Message, MessageField};
use serde::Serialize;

const FLOAT: i32 = 1;
const INT64: i32 = 7;
const POSITION: &str = "__runtime_position_embeddings";
const BIAS: &str = "__runtime_group_log_multiplicity";

pub struct Candidate {
    pub onnx: Vec<u8>,
    pub manifest: Manifest,
}

/// Contract for preparing an input. The caller must check the uniform tail
/// and supply position averages and log multiplicities for the rows it groups.
#[derive(Serialize)]
pub struct Manifest {
    pub feature_input: String,
    pub position_input: &'static str,
    pub multiplicity_input: &'static str,
    pub original_position_table: String,
    pub output: String,
    pub convolution_output: String,
    pub frontend_channels: usize,
    pub frontend_stride: usize,
    pub conservative_halo: usize,
    pub original_rows: usize,
    pub retained_rows: usize,
    pub attention_sites: usize,
}

/// Host inputs for the specialized encoder. Positions use row-major layout.
pub struct PreparedInput {
    pub features: Vec<f32>,
    pub positions: Vec<f32>,
    pub log_multiplicity: Vec<f32>,
    pub active_rows: usize,
}

/// Immutable position weights and their row sums, shared by all requests for
/// a single source encoder.
pub struct PositionalSums {
    table: Vec<f32>,
    prefix: Vec<f64>,
    variation: Vec<f64>,
    rows: usize,
    channels: usize,
    ward: Option<WardLayouts>,
}

struct WardLayouts {
    width: usize,
    boundaries: Vec<Vec<usize>>,
    means: Option<WardMeans>,
}

struct WardMeans {
    offsets: Vec<Vec<usize>>,
    values: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Grouping {
    EqualRows,
    Variation,
    WardThrough(usize),
}

#[derive(Clone)]
struct InputGeometry {
    positions: Vec<f32>,
    log_multiplicity: Vec<f32>,
}

#[derive(Default)]
pub(crate) struct GeometryCache {
    latest: BTreeMap<usize, (usize, Grouping, InputGeometry)>,
}

fn last_active_frame(features: &[f32], frames: usize) -> Option<usize> {
    let (blocks, tail) = features.as_chunks::<32>();
    if blocks.iter().any(|block| {
        block
            .iter()
            .fold(false, |bad, value| bad | !value.is_finite())
    }) || tail.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let mut extent = 0;
    for channel in features.chunks_exact(frames) {
        let pad = channel[frames - 1];
        // Earlier positions cannot increase the observed extent.
        let (prefix, blocks) = channel[extent..].as_rchunks::<32>();
        if let Some(index) = blocks.iter().rposition(|block| {
            block
                .iter()
                .fold(false, |different, &value| different | (value != pad))
        }) {
            let inside = blocks[index].iter().rposition(|&value| value != pad)?;
            extent += prefix.len() + index * 32 + inside + 1;
        } else if let Some(index) = prefix.iter().rposition(|&value| value != pad) {
            extent += index + 1;
        }
    }
    extent.checked_sub(1)
}

impl PositionalSums {
    pub fn from_onnx(source: &[u8], manifest: &Manifest) -> Result<Self> {
        let model =
            ModelProto::parse_from_bytes(source).context("parse temporal encoder weights")?;
        let table = model
            .graph
            .as_ref()
            .and_then(|graph| {
                graph
                    .initializer
                    .iter()
                    .find(|v| v.name == manifest.original_position_table)
            })
            .context("temporal encoder has no original position table")?;
        let [rows, channels] = table.dims.as_slice() else {
            anyhow::bail!("expected a rank-two temporal position table");
        };
        let channels = usize::try_from(*channels)?;
        let rows = usize::try_from(*rows)?;
        let count = rows
            .checked_mul(channels)
            .context("position table too large")?;
        anyhow::ensure!(
            rows == manifest.original_rows
                && channels > 0
                && table.data_type == FLOAT
                && !external(table),
            "invalid temporal position weights"
        );
        let weights = if table.raw_data.is_empty() {
            table.float_data.clone()
        } else {
            anyhow::ensure!(
                count.checked_mul(4) == Some(table.raw_data.len()),
                "invalid position weight bytes"
            );
            table
                .raw_data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        };
        anyhow::ensure!(
            weights.len() == count && weights.iter().all(|v| v.is_finite()),
            "position table has nonfinite or missing weights"
        );
        let mut prefix = Vec::with_capacity(
            count
                .checked_add(channels)
                .context("position sums too large")?,
        );
        prefix.resize(channels, 0.0);
        for (i, &sample) in weights.iter().enumerate() {
            prefix.push(prefix[i] + f64::from(sample));
        }
        let mut variation = Vec::with_capacity(rows.saturating_add(1));
        variation.extend([0.0, 0.0]);
        let points = weights.chunks_exact(channels);
        for (left, right) in points.clone().zip(points.skip(1)) {
            let distance = left
                .iter()
                .zip(right)
                .map(|(&a, &b)| (f64::from(b) - f64::from(a)).powi(2))
                .sum::<f64>();
            variation.push(variation.last().copied().unwrap_or_default() + distance);
        }
        Ok(Self {
            table: weights,
            prefix,
            variation,
            rows,
            channels,
            ward: None,
        })
    }

    pub(crate) fn precompute_ward(&mut self, width: usize, halo: usize) {
        self.ward = self.ward_layouts(width, halo);
    }

    fn ward_layouts(&self, width: usize, halo: usize) -> Option<WardLayouts> {
        // Keep preparation storage within the scale of the loaded position table.
        if width >= self.rows || width.checked_mul(width)? > self.table.len() {
            return None;
        }
        let end = self.rows.checked_sub(halo)?;
        let limit = width.checked_sub(halo.checked_mul(2)?.checked_add(1)?)?;
        let boundaries = (0..=limit)
            .take_while(|&active| active + 24.max(active.div_ceil(16)) <= width)
            .map(|active| self.ward_ends(active, end, width - halo - active))
            .collect::<Option<Vec<_>>>()?;
        let means = self.ward_means(&boundaries);
        Some(WardLayouts {
            width,
            boundaries,
            means,
        })
    }

    fn ward_means(&self, boundaries: &[Vec<usize>]) -> Option<WardMeans> {
        let mut shared = BTreeMap::new();
        let mut values = Vec::new();
        let mut offsets = Vec::with_capacity(boundaries.len());
        for (active, ends) in boundaries.iter().enumerate() {
            let mut layout = Vec::with_capacity(ends.len());
            let mut left = active;
            for &right in ends {
                let offset = match shared.entry((left, right)) {
                    std::collections::btree_map::Entry::Occupied(existing) => *existing.get(),
                    std::collections::btree_map::Entry::Vacant(span) => {
                        let offset = values.len();
                        if offset + self.channels > self.table.len() {
                            return None;
                        }
                        self.append_average(left, right, &mut values);
                        span.insert(offset);
                        offset
                    }
                };
                layout.push(offset);
                left = right;
            }
            offsets.push(layout);
        }
        Some(WardMeans { offsets, values })
    }

    /// Return no input for a missing uniform suffix or insufficient crop halo.
    pub fn prepare(&self, manifest: &Manifest, features: &[f32]) -> Option<PreparedInput> {
        let active = self.active_rows(manifest, features)?;
        self.prepare_active(
            manifest,
            features,
            manifest.retained_rows,
            active,
            Grouping::EqualRows,
        )
    }

    /// Choose the first eligible compilation bucket without rescanning the
    /// source tensor or building inputs for widths that will be skipped.
    pub(crate) fn prepare_bucket(
        &self,
        manifest: &Manifest,
        features: &[f32],
        widths: &[usize],
        widen: bool,
        grouping: Grouping,
        cache: &mut GeometryCache,
    ) -> Option<(usize, PreparedInput)> {
        let active = self.active_rows(manifest, features)?;
        let margin = 24.max(active.div_ceil(16));
        let minimum = active.checked_add(margin)?;
        let mut eligible = widths.iter().copied().filter(|&width| width >= minimum);
        let first = eligible.next()?;
        let width = if widen {
            eligible.next().unwrap_or(first)
        } else {
            first
        };
        let geometry = match cache.latest.entry(width) {
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                if entry.get().0 != active || entry.get().1 != grouping {
                    entry.insert((
                        active,
                        grouping,
                        self.prepare_geometry(manifest, width, active, grouping)?,
                    ));
                }
                &entry.into_mut().2
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                &entry
                    .insert((
                        active,
                        grouping,
                        self.prepare_geometry(manifest, width, active, grouping)?,
                    ))
                    .2
            }
        };
        Some((
            width,
            self.prepare_input(manifest, features, width, active, geometry.clone())?,
        ))
    }

    pub(crate) fn prepare_retry(
        &self,
        manifest: &Manifest,
        features: &[f32],
        width: usize,
        active: usize,
        extra: usize,
        grouping: Grouping,
    ) -> Option<PreparedInput> {
        let limit =
            width.checked_sub(manifest.conservative_halo.checked_mul(2)?.checked_add(1)?)?;
        let retained = active.checked_add(extra)?.min(limit);
        if retained <= active {
            return None;
        }
        self.prepare_active(manifest, features, width, retained, grouping)
    }

    fn active_rows(&self, manifest: &Manifest, features: &[f32]) -> Option<usize> {
        let stride = manifest.frontend_stride;
        let halo = manifest.conservative_halo;
        let frames = self.rows.checked_mul(stride)?;
        if self.rows != manifest.original_rows
            || frames == 0
            || halo == 0
            || frames.checked_mul(manifest.frontend_channels)? != features.len()
        {
            return None;
        }
        let last_nonpadding = last_active_frame(features, frames)?;
        Some(
            last_nonpadding
                .checked_add(1)?
                .checked_add(halo)?
                .div_ceil(stride),
        )
    }

    fn prepare_active(
        &self,
        manifest: &Manifest,
        features: &[f32],
        width: usize,
        active: usize,
        grouping: Grouping,
    ) -> Option<PreparedInput> {
        let geometry = self.prepare_geometry(manifest, width, active, grouping)?;
        self.prepare_input(manifest, features, width, active, geometry)
    }

    fn prepare_input(
        &self,
        manifest: &Manifest,
        features: &[f32],
        width: usize,
        active: usize,
        geometry: InputGeometry,
    ) -> Option<PreparedInput> {
        let stride = manifest.frontend_stride;
        let frames = self.rows.checked_mul(stride)?;
        let feature_width = width.checked_mul(stride)?;
        let mut cropped =
            Vec::with_capacity(manifest.frontend_channels.checked_mul(feature_width)?);
        for channel in features.chunks_exact(frames) {
            cropped.extend_from_slice(&channel[..feature_width]);
        }
        Some(PreparedInput {
            features: cropped,
            positions: geometry.positions,
            log_multiplicity: geometry.log_multiplicity,
            active_rows: active,
        })
    }

    fn prepare_geometry(
        &self,
        manifest: &Manifest,
        width: usize,
        active: usize,
        grouping: Grouping,
    ) -> Option<InputGeometry> {
        let halo = manifest.conservative_halo;
        if width >= self.rows || active.checked_add(halo.checked_mul(2)?)? >= width {
            return None;
        }
        let mut positions = Vec::with_capacity(width.checked_mul(self.channels)?);
        positions.extend_from_slice(&self.table[..active * self.channels]);
        let tail_end = self.rows - halo;
        let groups = width - halo - active;
        let ward_layouts = self.ward.as_ref().filter(|layouts| layouts.width == width);
        let ward = match grouping {
            Grouping::WardThrough(maximum) if width <= maximum => Some(
                match ward_layouts.and_then(|layouts| layouts.boundaries.get(active)) {
                    Some(boundaries) => Cow::Borrowed(boundaries.as_slice()),
                    None => Cow::Owned(self.ward_ends(active, tail_end, groups)?),
                },
            ),
            _ => None,
        };
        let ward_means = ward.as_ref().and_then(|_| {
            let means = ward_layouts?.means.as_ref()?;
            Some((means.offsets.get(active)?, means.values.as_slice()))
        });
        let mut log_multiplicity = vec![0.0; width];
        let spacing = (tail_end - active) as f64 / groups as f64;
        let variation = match grouping {
            Grouping::EqualRows => None,
            Grouping::Variation | Grouping::WardThrough(_) => Some(self.variation.as_slice()),
        };
        let energy = variation.and_then(|variation| {
            let start = variation[active + 1];
            let span = variation[tail_end] - start;
            (span > 0.0).then_some((variation, start, span))
        });
        let mut left = active;
        for group in 1..=groups {
            // The terminal boundary is explicit so accumulated rounding cannot
            // omit a row before the right convolution halo.
            let right = if let Some(ends) = &ward {
                ends[group - 1]
            } else if group == groups {
                tail_end
            } else if let Some((variation, start, span)) = energy {
                let target = start + (group as f64 / groups as f64) * span;
                let earliest = left + 1;
                let latest = tail_end - (groups - group);
                variation_cut(variation, earliest, latest, target)
            } else {
                (active as f64 + group as f64 * spacing) as usize
            };
            let count = right.checked_sub(left)?;
            if count == 0 {
                return None;
            }
            if let Some((offsets, values)) = ward_means {
                positions.extend_from_slice(&values[offsets[group - 1]..][..self.channels]);
            } else {
                self.append_average(left, right, &mut positions);
            }
            log_multiplicity[active + group - 1] = (count as f32).ln();
            left = right;
        }
        positions.extend_from_slice(&self.table[tail_end * self.channels..]);
        Some(InputGeometry {
            positions,
            log_multiplicity,
        })
    }

    fn append_average(&self, left: usize, right: usize, positions: &mut Vec<f32>) {
        let count = (right - left) as f64;
        for channel in 0..self.channels {
            let sum = self.prefix[right * self.channels + channel]
                - self.prefix[left * self.channels + channel];
            positions.push((sum / count) as f32);
        }
    }

    fn ward_ends(&self, start: usize, stop: usize, count: usize) -> Option<Vec<usize>> {
        let mut ends: Vec<_> = (1..=stop).collect();
        let mut previous: Vec<_> = (0..stop).map(|row| row.saturating_sub(1)).collect();
        let mut merges = BinaryHeap::with_capacity(stop - start);
        for left in start..stop - 1 {
            merges.push(Reverse(self.ward_merge(left, left + 1, left + 2)));
        }
        let mut remaining = stop - start;
        while remaining > count {
            let Reverse(merge) = merges.pop()?;
            let WardMerge {
                left,
                middle,
                right,
                ..
            } = merge;
            if ends[left] != middle || ends[middle] != right {
                continue;
            }
            ends[left] = right;
            ends[middle] = middle;
            remaining -= 1;
            if left > start {
                let before = previous[left];
                merges.push(Reverse(self.ward_merge(before, left, right)));
            }
            if right < stop {
                previous[right] = left;
                merges.push(Reverse(self.ward_merge(left, right, ends[right])));
            }
        }
        let mut boundaries = Vec::with_capacity(count);
        let mut left = start;
        for _ in 0..count {
            left = ends[left];
            boundaries.push(left);
        }
        (left == stop).then_some(boundaries)
    }

    fn ward_merge(&self, left: usize, middle: usize, right: usize) -> WardMerge {
        let channels = self.channels;
        let sum = |row: usize| &self.prefix[row * channels..][..channels];
        let a = (middle - left) as f64;
        let b = (right - middle) as f64;
        let inv_a = a.recip();
        let inv_b = b.recip();
        let distance = sum(middle)
            .iter()
            .zip(sum(left))
            .zip(sum(right))
            .map(|((&middle, &left), &right)| {
                let difference = (middle - left) * inv_a - (right - middle) * inv_b;
                difference * difference
            })
            .sum::<f64>();
        WardMerge {
            cost: distance * (a * b / (a + b)),
            left,
            middle,
            right,
        }
    }
}

struct WardMerge {
    cost: f64,
    left: usize,
    middle: usize,
    right: usize,
}

impl Ord for WardMerge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cost.total_cmp(&other.cost).then_with(|| {
            (self.left, self.middle, self.right).cmp(&(other.left, other.middle, other.right))
        })
    }
}

impl PartialOrd for WardMerge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for WardMerge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for WardMerge {}

fn variation_cut(variation: &[f64], earliest: usize, latest: usize, target: f64) -> usize {
    let offset = variation[earliest..=latest].partition_point(|&energy| energy < target);
    (earliest + offset).min(latest)
}

#[cfg(test)]
mod tests {
    use super::{GeometryCache, Grouping, Manifest, PositionalSums, variation_cut};

    #[test]
    fn cached_geometry_reuses_positions_without_reusing_audio() {
        let table: Vec<_> = (0..128).map(|row| row as f32).collect();
        let mut prefix = vec![0.0];
        for &position in &table {
            prefix.push(prefix.last().unwrap() + f64::from(position));
        }
        let positions = PositionalSums {
            table,
            prefix,
            variation: Vec::new(),
            rows: 128,
            channels: 1,
            ward: None,
        };
        let manifest = Manifest {
            feature_input: String::new(),
            position_input: "",
            multiplicity_input: "",
            original_position_table: String::new(),
            output: String::new(),
            convolution_output: String::new(),
            frontend_channels: 2,
            frontend_stride: 1,
            conservative_halo: 4,
            original_rows: 128,
            retained_rows: 64,
            attention_sites: 0,
        };
        let mut features = vec![0.0; 256];
        let mut cache = GeometryCache::default();
        let mut prepared = |features: &[f32]| {
            let (_, cached) = positions
                .prepare_bucket(
                    &manifest,
                    features,
                    &[64],
                    false,
                    Grouping::EqualRows,
                    &mut cache,
                )
                .unwrap();
            let uncached = positions.prepare(&manifest, features).unwrap();
            assert_eq!(cached.active_rows, uncached.active_rows);
            assert_eq!(cached.features, uncached.features);
            assert_eq!(cached.positions, uncached.positions);
            assert_eq!(cached.log_multiplicity, uncached.log_multiplicity);
            cached
        };
        features[128 + 9] = 1.0;
        let first = prepared(&features);
        features[128 + 9] = 2.0;
        let repeated = prepared(&features);
        assert_eq!(first.log_multiplicity, repeated.log_multiplicity);
        assert_ne!(first.features, repeated.features);
        features[33] = 3.0;
        let shifted = prepared(&features);
        assert_ne!(first.positions, shifted.positions);
        assert_ne!(first.log_multiplicity, shifted.log_multiplicity);
    }

    #[test]
    fn ward_merges_least_cost_adjacent_spans() {
        let weights = [0.0f32, 0.125, 10.0, 10.125, 30.0];
        let mut prefix = vec![0.0];
        for weight in weights {
            prefix.push(prefix.last().unwrap() + f64::from(weight));
        }
        let positions = PositionalSums {
            table: weights.to_vec(),
            prefix,
            variation: Vec::new(),
            rows: weights.len(),
            channels: 1,
            ward: None,
        };
        assert_eq!(positions.ward_ends(0, 5, 3), Some(vec![2, 4, 5]));
        assert_eq!(positions.ward_ends(1, 5, 1), Some(vec![5]));
        let means = positions
            .ward_means(&[vec![2, 4, 5], vec![2, 4, 5]])
            .unwrap();
        assert_eq!(means.offsets, [vec![0, 1, 2], vec![3, 1, 2]]);
        assert_eq!(means.values, [0.0625, 10.0625, 30.0, 0.125]);

        let mut positions = PositionalSums {
            table: vec![0.0; 128 * 32],
            prefix: vec![0.0; 129 * 32],
            variation: Vec::new(),
            rows: 128,
            channels: 32,
            ward: None,
        };
        positions.precompute_ward(48, 4);
        let layouts = positions.ward.as_ref().unwrap();
        assert_eq!(layouts.boundaries.len(), 25);
        for (active, boundaries) in layouts.boundaries.iter().enumerate() {
            assert_eq!(
                positions.ward_ends(active, 124, 44 - active).as_ref(),
                Some(boundaries)
            );
        }
    }

    #[test]
    fn variation_cuts_leave_space_for_every_group() {
        let variation = [0.0, 0.0, 1.0, 30.0, 30.0, 31.0, 33.0];
        let first = variation_cut(&variation, 2, 4, 12.0);
        assert_eq!(first, 3);
        assert_eq!(variation_cut(&variation, first + 1, 5, 20.0), 4);
        assert_eq!(variation_cut(&variation, 4, 5, 32.0), 5);
    }
}

struct Nodes<'a> {
    graph: &'a GraphProto,
    producers: BTreeMap<&'a str, usize>,
    constants: BTreeMap<&'a str, &'a TensorProto>,
    consumers: BTreeMap<&'a str, Vec<usize>>,
}

impl<'a> Nodes<'a> {
    fn new(graph: &'a GraphProto) -> Option<Self> {
        let mut declared = BTreeSet::new();
        let mut producers = BTreeMap::new();
        let mut constants = BTreeMap::new();
        let mut consumers = BTreeMap::<_, Vec<_>>::new();
        for value in &graph.input {
            if !declared.insert(value.name.as_str()) {
                return None;
            }
        }
        for weight in &graph.initializer {
            if !declared.insert(weight.name.as_str()) || external(weight) {
                return None;
            }
            constants.insert(weight.name.as_str(), weight);
        }
        for (index, node) in graph.node.iter().enumerate() {
            if (!node.domain.is_empty() && node.domain != "ai.onnx")
                || !node.overload.is_empty()
                || node.attribute.iter().any(|attribute| {
                    attribute.g.is_some()
                        || !attribute.graphs.is_empty()
                        || attribute.t.as_ref().is_some_and(external)
                        || attribute.tensors.iter().any(external)
                })
            {
                return None;
            }
            for name in node.input.iter().filter(|name| !name.is_empty()) {
                if !declared.contains(name.as_str()) {
                    return None;
                }
                consumers.entry(name.as_str()).or_default().push(index);
            }
            for name in node.output.iter().filter(|name| !name.is_empty()) {
                if !declared.insert(name.as_str()) {
                    return None;
                }
                producers.insert(name.as_str(), index);
            }
            if node.op_type == "Constant"
                && let [output] = node.output.as_slice()
                && let Some(tensor) = node
                    .attribute
                    .iter()
                    .find(|a| a.name == "value")
                    .and_then(|attribute| attribute.t.as_ref())
            {
                constants.insert(output.as_str(), tensor);
            }
        }
        if declared.contains(POSITION) || declared.contains(BIAS) {
            return None;
        }
        Some(Self {
            graph,
            producers,
            constants,
            consumers,
        })
    }

    fn producer(&self, output: &str) -> Option<&'a NodeProto> {
        self.producers.get(output).map(|&at| &self.graph.node[at])
    }

    fn projection_root(&self, mut port: &'a str) -> Option<&'a str> {
        let mut projected = false;
        while let Some(node) = self.producer(port) {
            match (node.op_type.as_str(), node.input.as_slice()) {
                ("Reshape" | "Transpose" | "Identity", [input, ..]) => port = input,
                ("Cast", [input]) if int(node, "to") == Some(FLOAT.into()) => port = input,
                ("MatMul", [input, weight]) if self.constants.contains_key(weight.as_str()) => {
                    projected = true;
                    port = input;
                }
                ("Add" | "Mul", [left, right]) if self.constants.contains_key(left.as_str()) => {
                    port = right;
                }
                ("Add" | "Mul", [left, right]) if self.constants.contains_key(right.as_str()) => {
                    port = left;
                }
                _ => break,
            }
        }
        (projected && !self.constants.contains_key(port)).then_some(port)
    }

    fn depends_on(&self, value: &'a str, ancestor: &str) -> bool {
        let mut work = vec![value];
        let mut visited = BTreeSet::new();
        while let Some(port) = work.pop() {
            if port == ancestor {
                return true;
            }
            if visited.insert(port)
                && let Some(producer) = self.producer(port)
            {
                work.extend(producer.input.iter().map(String::as_str));
            }
        }
        false
    }

    fn attention(&self, node: &'a NodeProto, position_value: &str) -> Option<()> {
        let [input] = node.input.as_slice() else {
            return None;
        };
        let [output] = node.output.as_slice() else {
            return None;
        };
        let &score = self.producers.get(input.as_str())?;
        let [context] = self.consumers.get(output.as_str())?.as_slice() else {
            return None;
        };
        let score = &self.graph.node[score];
        let context = &self.graph.node[*context];
        let [query, key] = score.input.as_slice() else {
            return None;
        };
        let [probabilities, value] = context.input.as_slice() else {
            return None;
        };
        let transpose = self.producer(key)?;
        if score.op_type != "MatMul"
            || context.op_type != "MatMul"
            || probabilities != output
            || !matches!(int(node, "axis"), Some(-1 | 2))
            || transpose.op_type != "Transpose"
            || ints(transpose, "perm") != Some(&[0, 2, 1])
        {
            return None;
        }
        let root = self.projection_root(query)?;
        (self.projection_root(key)? == root
            && self.projection_root(value)? == root
            && self.depends_on(root, position_value))
        .then_some(())
    }
}

fn external(tensor: &TensorProto) -> bool {
    tensor.data_location.enum_value() != Ok(DataLocation::DEFAULT)
        || !tensor.external_data.is_empty()
}

fn int(node: &NodeProto, key: &str) -> Option<i64> {
    node.attribute
        .iter()
        .find(|a| a.name == key && a.type_.enum_value() == Ok(AttributeType::INT))
        .map(|a| a.i)
}

fn ints<'a>(node: &'a NodeProto, key: &str) -> Option<&'a [i64]> {
    node.attribute
        .iter()
        .find(|a| a.name == key && a.type_.enum_value() == Ok(AttributeType::INTS))
        .map(|a| a.ints.as_slice())
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Prefix {
    input_channels: usize,
    channels: usize,
    stride: usize,
    halo: usize,
}

fn temporal_prefix(index: &Nodes<'_>, input: &str, seam: &str) -> Option<Prefix> {
    let at = *index.producers.get(seam)?;
    let mut values = BTreeMap::new();
    for node in &index.graph.node[..=at] {
        let [output] = node.output.as_slice() else {
            continue;
        };
        let geometry = if node.op_type == "Conv" {
            let [source, weight, rest @ ..] = node.input.as_slice() else {
                continue;
            };
            let tensor = *index.constants.get(weight.as_str())?;
            let [out, channels, kernel] = tensor.dims.as_slice() else {
                return None;
            };
            let [step] = ints(node, "strides")? else {
                return None;
            };
            let [left, right] = ints(node, "pads")? else {
                return None;
            };
            if tensor.data_type != FLOAT
                || *channels <= 0
                || *out <= 0
                || *kernel <= 0
                || *step <= 0
                || *left < 0
                || left != right
                || left.checked_add(*right)? != kernel - 1
                || int(node, "group").unwrap_or(1) != 1
                || ints(node, "dilations").unwrap_or(&[1]) != [1]
                || node
                    .attribute
                    .iter()
                    .any(|attribute| attribute.name == "auto_pad")
                || !(rest.is_empty()
                    || rest.len() == 1
                        && index.constants.get(rest[0].as_str()).is_some_and(|bias| {
                            bias.data_type == FLOAT && bias.dims.as_slice() == [*out]
                        }))
            {
                return None;
            }
            let channels = usize::try_from(*channels).ok()?;
            let previous: Prefix = if source == input {
                Prefix {
                    input_channels: channels,
                    channels,
                    stride: 1,
                    halo: 0,
                }
            } else {
                *values.get(source.as_str())?
            };
            if previous.channels != channels {
                return None;
            }
            Prefix {
                channels: usize::try_from(*out).ok()?,
                stride: previous.stride.checked_mul(usize::try_from(*step).ok()?)?,
                halo: previous.halo.checked_add(
                    previous
                        .stride
                        .checked_mul(usize::try_from(kernel - 1).ok()?)?,
                )?,
                ..previous
            }
        } else {
            let unary = matches!(
                node.op_type.as_str(),
                "Identity" | "Erf" | "Relu" | "Tanh" | "Gelu"
            );
            let binary = matches!(node.op_type.as_str(), "Add" | "Mul" | "Div" | "Sub");
            if !(unary && node.input.len() == 1 || binary && node.input.len() == 2) {
                continue;
            }
            let mut geometry = None;
            for name in &node.input {
                if let Some(&item) = values.get(name.as_str()) {
                    if geometry.is_some_and(|first| first != item) {
                        return None;
                    }
                    geometry = Some(item);
                } else if !index
                    .constants
                    .get(name.as_str())
                    .is_some_and(|v| v.dims.is_empty() && v.data_type == FLOAT)
                {
                    geometry = None;
                    break;
                }
            }
            let Some(geometry) = geometry else { continue };
            geometry
        };
        values.insert(output.as_str(), geometry);
    }
    values.get(seam).copied()
}

fn match_graph(graph: &GraphProto) -> Option<(Manifest, usize, Vec<usize>)> {
    let [input] = graph.input.as_slice() else {
        return None;
    };
    let [output] = graph.output.as_slice() else {
        return None;
    };
    if !graph.sparse_initializer.is_empty() || !graph.quantization_annotation.is_empty() {
        return None;
    }
    let [output_batch, output_time, channels] = shape(output)? else {
        return None;
    };
    let channels = concrete(channels)?;
    let [batch, feature, time] = shape(input)? else {
        return None;
    };
    if concrete(batch).is_some_and(|size| size != 1)
        || concrete(output_batch).is_some_and(|size| size != 1)
    {
        return None;
    }
    let index = Nodes::new(graph)?;
    let mut matches = graph.node.iter().enumerate().filter_map(|(at, node)| {
        if node.op_type != "Add" || node.input.len() != 2 || node.output.len() != 1 {
            return None;
        }
        for side in 0..2 {
            let Some(&table) = index.constants.get(node.input[side].as_str()) else {
                continue;
            };
            let [positions, table_channels] = table.dims.as_slice() else {
                continue;
            };
            if table.data_type != FLOAT
                || *table_channels != i64::try_from(channels).ok()?
                || table.name != node.input[side]
            {
                continue;
            }
            let other = &node.input[1 - side];
            let Some(transpose) = index.producer(other) else {
                continue;
            };
            let [source] = transpose.input.as_slice() else {
                continue;
            };
            if transpose.op_type != "Transpose" || ints(transpose, "perm") != Some(&[0, 2, 1]) {
                continue;
            }
            let prefix = temporal_prefix(&index, &input.name, source)?;
            if prefix.channels != channels
                || concrete(feature).is_some_and(|size| size != prefix.input_channels)
            {
                continue;
            }
            let original = usize::try_from(*positions).ok()?;
            let original_input = original.checked_mul(prefix.stride)?;
            if concrete(time).is_some_and(|size| size != original_input)
                || concrete(output_time).is_some_and(|size| size != original)
                || original <= prefix.halo.checked_mul(2)?
            {
                continue;
            }
            return Some((at, table.name.clone(), other.clone(), original, prefix));
        }
        None
    });
    let (position_node, table, convolution_output, original, prefix) = matches.next()?;
    if matches.next().is_some()
        || index.consumers.get(table.as_str())?.as_slice() != [position_node]
        || !graph.initializer.iter().any(|weight| weight.name == table)
    {
        return None;
    }
    let mut attention = Vec::new();
    let position_value = &graph.node[position_node].output[0];
    for (at, node) in graph.node.iter().enumerate() {
        if node.op_type == "Softmax" {
            let name = format!("__mesh_temporal_scores_{at}");
            if at <= position_node
                || index.producers.contains_key(name.as_str())
                || index.constants.contains_key(name.as_str())
                || input.name == name
            {
                return None;
            }
            index.attention(node, position_value)?;
            attention.push(at);
        }
    }
    if attention.is_empty() {
        return None;
    }
    Some((
        Manifest {
            feature_input: input.name.clone(),
            position_input: POSITION,
            multiplicity_input: BIAS,
            original_position_table: table,
            output: output.name.clone(),
            convolution_output,
            frontend_channels: prefix.input_channels,
            frontend_stride: prefix.stride,
            conservative_halo: prefix.halo,
            original_rows: original,
            retained_rows: original,
            attention_sites: attention.len(),
        },
        position_node,
        attention,
    ))
}

fn shape(value: &ValueInfoProto) -> Option<&[Dimension]> {
    let ty = value.type_.as_ref()?.tensor_type();
    (ty.elem_type == FLOAT).then_some(&ty.shape.as_ref()?.dim[..])
}

fn concrete(value: &Dimension) -> Option<usize> {
    let Some(dimension::Value::DimValue(size)) = value.value else {
        return None;
    };
    usize::try_from(size).ok().filter(|&n| n > 0)
}

fn port(name: &str, dims: &[usize]) -> Result<ValueInfoProto> {
    Ok(ValueInfoProto {
        name: name.into(),
        type_: MessageField::some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: FLOAT,
                shape: MessageField::some(TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|&size| {
                            Ok(Dimension {
                                value: Some(dimension::Value::DimValue(i64::try_from(size)?)),
                                ..Default::default()
                            })
                        })
                        .collect::<Result<_>>()?,
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// Emit a fixed-width private encoder variant from the unchanged source ONNX.
/// Returns no candidate for graphs without the supported temporal and
/// unmasked self-attention structure.
pub fn prepare(source: &[u8], width: usize) -> Result<Option<Candidate>> {
    prepare_with_layout(source, width, false)
}

/// Use a singleton spatial axis for the temporal convolutions on ANE.
pub fn prepare_for_ane(source: &[u8], width: usize) -> Result<Option<Candidate>> {
    prepare_with_layout(source, width, true)
}

pub(crate) fn inspect(source: &[u8]) -> Result<Option<Manifest>> {
    Ok(parse_supported(source)?
        .and_then(|model| match_graph(model.graph.as_ref()?).map(|(manifest, _, _)| manifest)))
}

fn parse_supported(source: &[u8]) -> Result<Option<ModelProto>> {
    let model = ModelProto::parse_from_bytes(source).context("parse temporal encoder ONNX")?;
    if !model.functions.is_empty()
        || !model.training_info.is_empty()
        || !model
            .opset_import
            .iter()
            .any(|op| (op.domain.is_empty() || op.domain == "ai.onnx") && op.version >= 13)
    {
        return Ok(None);
    }
    Ok(Some(model))
}

fn prepare_with_layout(
    source: &[u8],
    width: usize,
    spatial_convolution: bool,
) -> Result<Option<Candidate>> {
    let Some(mut model) = parse_supported(source)? else {
        return Ok(None);
    };
    let Some(graph) = model.graph.as_mut() else {
        return Ok(None);
    };
    let Some((mut manifest, position_at, attention)) = match_graph(graph) else {
        return Ok(None);
    };
    if width >= manifest.original_rows || width <= manifest.conservative_halo.saturating_mul(2) {
        return Ok(None);
    }
    manifest.retained_rows = width;
    let channels = concrete(&shape(&graph.output[0]).context("missing encoder output shape")?[2])
        .context("missing encoder hidden width")?;
    let features = width
        .checked_mul(manifest.frontend_stride)
        .context("temporal shape overflow")?;
    graph.input[0] = port(
        &manifest.feature_input,
        &[1, manifest.frontend_channels, features],
    )?;
    graph.input.push(port(POSITION, &[width, channels])?);
    graph.input.push(port(BIAS, &[1, 1, width])?);
    graph.output[0] = port(&manifest.output, &[1, width, channels])?;
    graph.value_info.clear();
    graph
        .initializer
        .retain(|value| value.name != manifest.original_position_table);
    let nodes = std::mem::take(&mut graph.node);
    for (at, mut node) in nodes.into_iter().enumerate() {
        if at == position_at {
            for input in &mut node.input {
                if *input == manifest.original_position_table {
                    *input = POSITION.into();
                }
            }
        }
        if attention.binary_search(&at).is_ok() {
            let adjusted = format!("__mesh_temporal_scores_{at}");
            graph.node.push(NodeProto {
                op_type: "Add".into(),
                input: vec![
                    std::mem::replace(&mut node.input[0], adjusted.clone()),
                    BIAS.into(),
                ],
                output: vec![adjusted],
                ..Default::default()
            });
        }
        graph.node.push(node);
    }
    if spatial_convolution && !lift_convolution_rank(graph) {
        return Ok(None);
    }
    Ok(Some(Candidate {
        onnx: model.write_to_bytes()?,
        manifest,
    }))
}

fn lift_convolution_rank(graph: &mut GraphProto) -> bool {
    const PREFIX: &str = "__mesh_temporal_conv_";
    const AXIS: &str = "__mesh_temporal_conv_axis";
    if graph
        .input
        .iter()
        .any(|value| value.name.starts_with(PREFIX))
        || graph
            .initializer
            .iter()
            .any(|weight| weight.name.starts_with(PREFIX))
        || graph
            .node
            .iter()
            .flat_map(|node| &node.output)
            .any(|name| name.starts_with(PREFIX))
    {
        return false;
    }
    let weights: BTreeMap<_, _> = graph
        .initializer
        .iter()
        .map(|weight| (weight.name.as_str(), weight))
        .collect();
    let mut lifted = Vec::new();
    let mut nodes = Vec::new();
    for (at, node) in graph.node.iter().enumerate() {
        if node.op_type != "Conv" {
            nodes.push(node.clone());
            continue;
        }
        let [input, name, rest @ ..] = node.input.as_slice() else {
            return false;
        };
        let Some(&weight) = weights.get(name.as_str()) else {
            return false;
        };
        if weight.dims.len() == 4 {
            nodes.push(node.clone());
            continue;
        }
        let [_, _, kernel] = *weight.dims else {
            return false;
        };
        let [output] = node.output.as_slice() else {
            return false;
        };
        if node
            .attribute
            .iter()
            .any(|attribute| match attribute.name.as_str() {
                "pads" | "dilations" | "strides" | "kernel_shape" => {
                    attribute.type_.enum_value() != Ok(AttributeType::INTS)
                }
                "group" => {
                    attribute.type_.enum_value() != Ok(AttributeType::INT) || attribute.i <= 0
                }
                _ => true,
            })
            || ints(node, "kernel_shape").is_some_and(|shape| shape != [kernel])
        {
            return false;
        }
        let [step] = ints(node, "strides").unwrap_or(&[1]) else {
            return false;
        };
        let [left, right] = ints(node, "pads").unwrap_or(&[0, 0]) else {
            return false;
        };
        let [dilation] = ints(node, "dilations").unwrap_or(&[1]) else {
            return false;
        };
        if *step <= 0
            || *dilation <= 0
            || *left < 0
            || *right < 0
            || kernel <= 0
            || rest.len() > 1
            || weight.data_type != FLOAT
        {
            return false;
        }
        let mut kernel_weight = weight.clone();
        kernel_weight.name = format!("{PREFIX}weight_{at}");
        kernel_weight.dims.insert(2, 1);
        let unsqueezed = format!("{PREFIX}input_{at}");
        let convolved = format!("{PREFIX}output_{at}");
        let mut conv = node.clone();
        conv.input[0] = unsqueezed.clone();
        conv.input[1] = kernel_weight.name.clone();
        conv.output[0] = convolved.clone();
        conv.attribute.retain(|attribute| attribute.name == "group");
        for (name, values) in [
            ("kernel_shape", vec![1, kernel]),
            ("pads", vec![0, *left, 0, *right]),
            ("strides", vec![*step, *step]),
            ("dilations", vec![*dilation, *dilation]),
        ] {
            conv.attribute.push(AttributeProto {
                name: name.into(),
                type_: AttributeType::INTS.into(),
                ints: values,
                ..Default::default()
            });
        }
        lifted.push(kernel_weight);
        nodes.push(NodeProto {
            op_type: "Unsqueeze".into(),
            input: vec![input.clone(), AXIS.into()],
            output: vec![unsqueezed],
            ..Default::default()
        });
        nodes.push(conv);
        nodes.push(NodeProto {
            op_type: "Squeeze".into(),
            input: vec![convolved, AXIS.into()],
            output: vec![output.clone()],
            ..Default::default()
        });
    }
    if lifted.is_empty() {
        return false;
    }
    let used: BTreeSet<_> = nodes
        .iter()
        .flat_map(|node| &node.input)
        .chain(graph.output.iter().map(|value| &value.name))
        .collect();
    graph
        .initializer
        .retain(|weight| used.contains(&weight.name));
    graph.initializer.extend(lifted);
    graph.initializer.push(TensorProto {
        name: AXIS.into(),
        data_type: INT64,
        dims: vec![1],
        int64_data: vec![2],
        ..Default::default()
    });
    graph.node = nodes;
    true
}
