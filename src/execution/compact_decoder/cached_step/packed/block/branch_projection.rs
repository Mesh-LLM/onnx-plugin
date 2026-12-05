//! Project normalized vocabulary scores only when a continuation needs review.

use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};

use super::{Writer, direct_ane, head, pair, tensor};
use crate::execution::compact_decoder::cached_step::body::Embeddings;

pub(super) struct Projection {
    program: direct_ane::Program,
    _directory: tempfile::TempDir,
}

pub(super) struct Scores {
    pub winner: [u16; 2],
    pub runner_up: [u16; 2],
    pub log_normalizer: u16,
}

impl Projection {
    pub(super) fn compile(
        backend: &direct_ane::Backend,
        table: &Embeddings,
        allowed: &[usize],
        eos: usize,
        scratch: &Path,
    ) -> Result<Self> {
        let directory = tempfile::Builder::new()
            .prefix("branch-score-")
            .tempdir_in(scratch)?;
        let weights = directory.path().join("weights");
        fs::create_dir(&weights)?;
        let mut writer = Writer::default();
        let head = head::Head::new(
            &mut writer,
            &weights.join("verifier.bin"),
            table,
            allowed,
            eos,
        )?;
        let input = "branch_hidden";
        let output = head.verify(&mut writer, input, 1, true)?;
        let branch = output.branch.context("missing normalized branch outputs")?;
        let winner = pair(&mut writer, &output.choice, 1);
        let runner_up = pair(&mut writer, &branch.runner_up, 1);
        let normalizer = branch.log_normalizer;
        let source = directory.path().join("model.mil");
        let mut file = BufWriter::new(fs::File::create(&source)?);
        writeln!(file, "program(1.3)")?;
        writeln!(
            file,
            "[buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3605.1.1\"}}, {{\"coremlc-version\", \"3600.25.2\"}}}})]",
        )?;
        writeln!(
            file,
            "{{\nfunc main<ios18>({} {input}) {{",
            tensor("fp16", &[1, table.columns])
        )?;
        writer.finish(&mut file)?;
        writeln!(file, "}} -> ({winner}, {runner_up}, {normalizer});\n}}")?;
        file.flush()?;
        let inputs = vec![direct_ane::Port::new(input, table.columns)?];
        let outputs = vec![
            direct_ane::Port::new(&winner, 2)?,
            direct_ane::Port::new(&runner_up, 2)?,
            direct_ane::Port::new(&normalizer, 1)?,
        ];
        // SAFETY: The generated score program has exactly the FP16 ports declared
        // above and retains the directory containing its original packed weights.
        let program = unsafe {
            backend.compile(
                &source,
                &scratch.join("branch-score-cache"),
                inputs,
                outputs,
            )
        }?;
        Ok(Self {
            program,
            _directory: directory,
        })
    }

    pub(super) fn score(&mut self, hidden: &[u16]) -> Result<Scores> {
        let input = self.program.input_mut(0)?;
        ensure!(
            input.len() == hidden.len(),
            "invalid branch activation width"
        );
        input.copy_from_slice(hidden);
        let outputs = self.program.execute_with_outputs(true)?;
        let winner = outputs
            .get(0)?
            .try_into()
            .context("invalid branch winner coordinate")?;
        let runner_up = outputs
            .get(1)?
            .try_into()
            .context("invalid branch runner-up coordinate")?;
        let [log_normalizer] = *outputs.get(2)? else {
            anyhow::bail!("invalid branch log normalizer");
        };
        Ok(Scores {
            winner,
            runner_up,
            log_normalizer,
        })
    }
}
