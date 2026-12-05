//! Tiled vocabulary projection and exact verification of draft token positions.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::super::count;
use super::weights::Blob;
use super::{PAGE, Writer, concat, tensor};
use crate::execution::compact_decoder::cached_step::body::Embeddings;

#[derive(Clone)]
struct Tile {
    weights: String,
    ids: String,
    rows: usize,
}

pub(super) struct Coordinates {
    pub page: String,
    pub slot: String,
}

pub(super) struct BranchScores {
    pub runner_up: Coordinates,
    pub log_normalizer: String,
}

pub(super) struct Verification {
    pub choice: Coordinates,
    pub gap: String,
    pub branch: Option<BranchScores>,
}

pub(super) struct Head {
    full: Vec<Tile>,
    draft: Vec<Tile>,
    full_ids: String,
    draft_ids: String,
    table: String,
    stop: Option<(usize, usize)>,
    columns: usize,
    yes: String,
    no: String,
    last_axis: String,
    invalid: String,
    floor: String,
    ceiling: String,
}

impl Head {
    pub fn new(
        writer: &mut Writer,
        path: &Path,
        table: &Embeddings,
        allowed: &[usize],
        eos: usize,
    ) -> Result<Self> {
        ensure!(
            table.columns > 0
                && table.values.len().is_multiple_of(table.columns)
                && allowed.len() >= 2
                && allowed.windows(2).all(|ids| ids[0] < ids[1])
                && allowed
                    .last()
                    .is_some_and(|&token| token < table.values.len() / table.columns),
            "invalid verified vocabulary layout"
        );
        let eos = allowed
            .binary_search(&eos)
            .map_err(|_| anyhow::anyhow!("stop token is absent from continuation vocabulary"))?;
        let pages = allowed.len().div_ceil(PAGE);
        ensure!(pages <= PAGE, "too many FP16 vocabulary coordinates");
        let mut blob = Blob::new(path)?;
        let mut full = Vec::with_capacity(pages);
        for ids in allowed.chunks(PAGE) {
            full.push(Tile::new(writer, &mut blob, table, ids)?);
        }
        // Derive the draft size from the eligible vocabulary. Keeping whole
        // pages lets the draft and full verifier share the packed weights.
        let draft_pages = if pages > 1 {
            ((pages - 1) / 2).max(1)
        } else {
            0
        };
        let mut draft = full[..draft_pages].to_vec();
        let stop = if eos / PAGE >= draft_pages && draft_pages > 0 {
            draft.push(Tile::new(writer, &mut blob, table, &allowed[eos..eos + 1])?);
            Some((eos / PAGE, eos % PAGE))
        } else {
            None
        };
        // For small vocabularies the full projection already fits one tile.
        if draft.is_empty() {
            draft.clone_from(&full);
        }
        let shape = [1, table.columns, pages, PAGE];
        let padded = pages * PAGE;
        let embeddings = (0..count(&shape)?).map(|at| {
            let column = at / padded;
            let row = at % padded;
            allowed
                .get(row)
                .map_or(0.0, |&token| table.values[token * table.columns + column])
        });
        let table_name = blob.half(writer, &shape, embeddings)?;
        let full_ids = blob.ids(writer, full.len())?;
        let draft_ids = blob.ids(writer, draft.len())?;
        blob.finish()?;
        Ok(Self {
            full,
            draft,
            table: table_name,
            full_ids,
            draft_ids,
            stop,
            columns: table.columns,
            yes: writer.bool(true),
            no: writer.bool(false),
            last_axis: writer.vector(&[-1]),
            invalid: writer.literal("fp16", "fp16(-1)"),
            floor: writer.literal("fp16", "fp16(-65504)"),
            ceiling: writer.literal("fp16", "fp16(65504)"),
        })
    }

    pub fn draft(&self, writer: &mut Writer, hidden: &str) -> (Coordinates, String) {
        let (mut choice, _, _) = self.score(
            writer,
            hidden,
            1,
            (&self.draft, &self.draft_ids),
            false,
            false,
        );
        if let Some((page, slot)) = self.stop {
            let last = ordinal(writer, self.draft.len() - 1);
            let chosen = binary(writer, "bool", &[1, 1], "equal", &choice.page, &last);
            let page = ordinal(writer, page);
            let slot = ordinal(writer, slot);
            choice.page = select(writer, &[1, 1], &chosen, &page, &choice.page);
            choice.slot = select(writer, &[1, 1], &chosen, &slot, &choice.slot);
        }
        let token = self.embed(writer, &choice);
        (choice, token)
    }

    pub fn verify(
        &self,
        writer: &mut Writer,
        hidden: &str,
        steps: usize,
        score_branch: bool,
    ) -> Result<Verification> {
        let (choice, gap, branch) = self.score(
            writer,
            hidden,
            steps,
            (&self.full, &self.full_ids),
            true,
            score_branch,
        );
        Ok(Verification {
            choice,
            gap: gap.context("missing full vocabulary margins")?,
            branch,
        })
    }

    fn score(
        &self,
        writer: &mut Writer,
        hidden: &str,
        batch: usize,
        (tiles, pages): (&[Tile], &str),
        margin: bool,
        branch: bool,
    ) -> (Coordinates, Option<String>, Option<BranchScores>) {
        let mut peaks = Vec::with_capacity(tiles.len());
        let mut slots = Vec::with_capacity(tiles.len());
        let mut seconds = Vec::with_capacity(tiles.len());
        let mut runner_up_slots = Vec::new();
        let mut sums = Vec::new();
        let zero = if branch {
            writer.literal("fp16", "fp16(0)")
        } else {
            String::new()
        };
        for tile in tiles {
            let shape = [batch, tile.rows];
            let product = writer.emit(
                &tensor("fp16", &shape),
                "matmul",
                &[
                    ("x", hidden),
                    ("y", &tile.weights),
                    ("transpose_x", &self.no),
                    ("transpose_y", &self.yes),
                ],
            );
            let magnitude = writer.emit(&tensor("fp16", &shape), "abs", &[("x", &product)]);
            let finite = binary(
                writer,
                "bool",
                &shape,
                "less_equal",
                &magnitude,
                &self.ceiling,
            );
            let clean = select(writer, &shape, &finite, &product, &self.floor);
            let best = self.reduce(writer, batch, &clean);
            let equal = binary(writer, "bool", &shape, "equal", &product, &best);
            let tied = binary(writer, "bool", &shape, "logical_and", &finite, &equal);
            let ids = select(writer, &shape, &tied, &tile.ids, &self.invalid);
            let slot = self.reduce(writer, batch, &ids);
            if margin {
                let chosen = binary(writer, "bool", &shape, "equal", &tile.ids, &slot);
                let remaining = select(writer, &shape, &chosen, &self.floor, &clean);
                let second = self.reduce(writer, batch, &remaining);
                if branch {
                    let other =
                        writer.emit(&tensor("bool", &shape), "logical_not", &[("x", &chosen)]);
                    let valid = binary(writer, "bool", &shape, "logical_and", &finite, &other);
                    runner_up_slots.push(
                        self.matching_coordinate(
                            writer, &shape, &product, &second, &tile.ids, &valid,
                        ),
                    );
                    let shift = binary(writer, "fp16", &shape, "sub", &clean, &best);
                    let exp = writer.emit(&tensor("fp16", &shape), "exp", &[("x", &shift)]);
                    let exp = select(writer, &shape, &finite, &exp, &zero);
                    sums.push(self.reduce_sum(writer, batch, &exp));
                }
                seconds.push(second);
            }
            peaks.push(best);
            slots.push(slot);
        }
        let shape = [batch, tiles.len()];
        let peaks = concat(writer, peaks.iter().map(String::as_str), &shape, 1);
        let slots = concat(writer, slots.iter().map(String::as_str), &shape, 1);
        let best = self.reduce(writer, batch, &peaks);
        let tied = binary(writer, "bool", &shape, "equal", &peaks, &best);
        let zero = ordinal(writer, 0);
        let nonempty = binary(writer, "bool", &shape, "greater_equal", &slots, &zero);
        let valid = binary(writer, "bool", &shape, "logical_and", &nonempty, &tied);
        let candidates = select(writer, &shape, &valid, pages, &self.invalid);
        let page = self.reduce(writer, batch, &candidates);
        let chosen = binary(writer, "bool", &shape, "equal", &candidates, &page);
        let winning_slots = select(writer, &shape, &chosen, &slots, &self.invalid);
        let slot = self.reduce(writer, batch, &winning_slots);
        let (gap, branch) = if margin {
            let seconds = concat(writer, seconds.iter().map(String::as_str), &shape, 1);
            let chosen = binary(writer, "bool", &shape, "equal", pages, &page);
            let others = select(writer, &shape, &chosen, &seconds, &peaks);
            let second = self.reduce(writer, batch, &others);
            let gap = binary(writer, "fp16", &[batch, 1], "sub", &best, &second);
            let scores = branch.then(|| {
                let runner_up = concat(
                    writer,
                    runner_up_slots.iter().map(String::as_str),
                    &shape,
                    1,
                );
                let eligible = select(writer, &shape, &chosen, &runner_up, &slots);
                let valid = binary(writer, "bool", &shape, "greater_equal", &eligible, &zero);
                let page =
                    self.matching_coordinate(writer, &shape, &others, &second, pages, &valid);
                let picked = binary(writer, "bool", &shape, "equal", pages, &page);
                let candidates = select(writer, &shape, &picked, &eligible, &self.invalid);
                let slot = self.reduce(writer, batch, &candidates);
                let shift = binary(writer, "fp16", &shape, "sub", &peaks, &best);
                let scale = writer.emit(&tensor("fp16", &shape), "exp", &[("x", &shift)]);
                let sums = concat(writer, sums.iter().map(String::as_str), &shape, 1);
                let mass = binary(writer, "fp16", &shape, "mul", &sums, &scale);
                let mass = self.reduce_sum(writer, batch, &mass);
                let log_normalizer = writer.emit(
                    &tensor("fp16", &[batch, 1]),
                    "log",
                    &[("epsilon", &zero), ("x", &mass)],
                );
                BranchScores {
                    runner_up: Coordinates { page, slot },
                    log_normalizer,
                }
            });
            (Some(gap), scores)
        } else {
            (None, None)
        };
        (Coordinates { page, slot }, gap, branch)
    }

    fn matching_coordinate(
        &self,
        writer: &mut Writer,
        shape: &[usize; 2],
        scores: &str,
        peak: &str,
        ids: &str,
        valid: &str,
    ) -> String {
        let equal = binary(writer, "bool", shape, "equal", scores, peak);
        let tied = binary(writer, "bool", shape, "logical_and", valid, &equal);
        let ids = select(writer, shape, &tied, ids, &self.invalid);
        self.reduce(writer, shape[0], &ids)
    }

    fn reduce(&self, writer: &mut Writer, batch: usize, input: &str) -> String {
        writer.emit(
            &tensor("fp16", &[batch, 1]),
            "reduce_max",
            &[
                ("x", input),
                ("axes", &self.last_axis),
                ("keep_dims", &self.yes),
            ],
        )
    }

    fn reduce_sum(&self, writer: &mut Writer, batch: usize, input: &str) -> String {
        writer.emit(
            &tensor("fp16", &[batch, 1]),
            "reduce_sum",
            &[
                ("x", input),
                ("axes", &self.last_axis),
                ("keep_dims", &self.yes),
            ],
        )
    }

    fn embed(&self, writer: &mut Writer, choice: &Coordinates) -> String {
        let xy = concat(
            writer,
            [choice.slot.as_str(), choice.page.as_str()].into_iter(),
            &[1, 2],
            1,
        );
        let dims = writer.vector(&[1, 1, 1, 2]);
        let coordinates = writer.reshape(&xy, "fp16", &[1, 1, 1, 2], &dims);
        let nearest = writer.literal("string", "string(\"nearest\")");
        let constant = writer.literal("string", "string(\"constant\")");
        let unnormalized = writer.literal("string", "string(\"unnormalized\")");
        let zero = ordinal(writer, 0);
        writer.emit(
            &tensor("fp16", &[1, self.columns, 1, 1]),
            "resample",
            &[
                ("x", &self.table),
                ("coordinates", &coordinates),
                ("sampling_mode", &nearest),
                ("padding_mode", &constant),
                ("padding_value", &zero),
                ("coordinates_mode", &unnormalized),
                ("align_corners", &self.yes),
            ],
        )
    }
}

impl Tile {
    fn new(
        writer: &mut Writer,
        blob: &mut Blob,
        embeddings: &Embeddings,
        ids: &[usize],
    ) -> Result<Self> {
        let shape = [ids.len(), embeddings.columns];
        let weights = blob.int8_rows(writer, shape, |index| {
            embeddings.row(ids[index]).context("missing projection row")
        })?;
        let ids = blob.ids(writer, ids.len())?;
        Ok(Self {
            weights,
            rows: shape[0],
            ids,
        })
    }
}

fn ordinal(writer: &mut Writer, value: usize) -> String {
    writer.literal("fp16", &format!("fp16({value})"))
}

fn binary(writer: &mut Writer, kind: &str, shape: &[usize], op: &str, x: &str, y: &str) -> String {
    writer.emit(&tensor(kind, shape), op, &[("x", x), ("y", y)])
}

fn select(
    writer: &mut Writer,
    shape: &[usize],
    condition: &str,
    chosen: &str,
    other: &str,
) -> String {
    writer.emit(
        &tensor("fp16", shape),
        "select",
        &[("cond", condition), ("a", chosen), ("b", other)],
    )
}
