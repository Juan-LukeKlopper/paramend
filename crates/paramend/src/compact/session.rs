//! Translated/adapted from the pinned Oasis reference implementation
//! (<https://huggingface.co/phanerozoic/oasis>, revision
//! 3d7967510c10fcdbca48a6ab325287ce3307d9fb, reference.py SHA-256
//! ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62).
//! Upstream attribution: the forward pass follows the equations Cactus
//! Compute published for Mirage, and its decoder follows the Needle 3
//! reference in cactus-compute (Apache-2.0). Licensed under Apache-2.0;
//! see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
//! Changes: translated to Rust/Burn; added checked shapes/identities,
//! typed errors, bounded caches/context and project APIs; arithmetic is
//! preserved where parity is claimed. File-level mapping is in
//! docs/reference/PROVENANCE.md.
//! Archive-bound incremental decoder with explicit FP32 K/V and causal history.
use super::{Archive, CrossMemory, Vocabulary, decoder::norm, incremental::LayerState};
use anyhow::{Result, ensure};
/// One archive-bound, image-bound compact session. Tokens are retained per request.
/// Each step executes one token and retains per-layer FP32 K/V, raw convolution
/// taps and Engram history. Cross K/V is prepared once per layer. This is not
/// official KV8. Attention cost grows with context length.
/// Archive bytes are borrowed and never expanded to dense model weights.
#[derive(Clone)]
pub struct Session<'m, 'a> {
    archive: &'m Archive<'a>,
    cross: std::sync::Arc<Vec<CrossMemory<'m, 'a>>>,
    states: Vec<LayerState>,
    tokens: Vec<usize>,
}
impl<'m, 'a> Session<'m, 'a> {
    /// Bind immutable original memory `[M,512]` and validity flags to an archive.
    /// Rejects invalid memory through the packed cross-memory contract. Owns prepared
    /// per-layer projections; no cross-request or global cache exists.
    pub fn new(archive: &'m Archive<'a>, memory: &[f32], valid: &[bool]) -> Result<Self> {
        ensure!(
            super::u32le(archive.data, 52) == 1536,
            "unsupported decoder context metadata"
        );
        archive.check_cq(0, &[8299, 512], 4)?;
        for layer in 0..8 {
            for (offset, rows) in [(1, 384), (2, 96), (3, 128), (9, 512), (10, 512)] {
                archive.check_cq(1 + 27 * layer + offset, &[rows, 512], 2)?;
            }
        }
        Ok(Self {
            archive,
            cross: std::sync::Arc::new(
                (0..8)
                    .map(|layer| archive.prepare_cross_memory(layer, memory, valid))
                    .collect::<Result<_>>()?,
            ),
            states: vec![LayerState::default(); 8],
            tokens: Vec::new(),
        })
    }
    /// Original consumed token IDs. The caller cannot mutate session identity.
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }
    /// Consume one original token and return 8299 FP32 logits for its successor.
    /// Rejects token IDs outside the table and prefixes beyond1536. A failed call
    /// leaves all state unchanged. K/V is append-only during a step. Undo copies
    /// only bounded convolution/Engram histories and records K/V lengths.
    pub fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        ensure!(
            token < 8299 && self.tokens.len() < 1536,
            "invalid session token or context overflow"
        );
        let undo: Vec<_> = self.states.iter().map(LayerState::mark).collect();
        self.tokens.push(token);
        let result = (|| {
            let row = self.archive.cq_row(0, token)?;
            let mut x: Vec<_> = (0..4)
                .flat_map(|_| row.iter().map(|v| v * 512f32.sqrt()))
                .collect();
            for (layer, state) in self.states.iter_mut().enumerate() {
                x = self.archive.incremental_layer(
                    layer,
                    &self.tokens,
                    &x,
                    state,
                    &self.cross[layer],
                )?;
            }
            let mut h: Vec<_> = (0..512)
                .map(|j| (0..4).map(|i| x[i * 512 + j]).sum::<f32>() / 4.)
                .collect();
            norm(&mut h, &self.archive.float_record(236, &[512])?);
            let logits = self.archive.matvec(0, &h)?;
            ensure!(
                logits.iter().all(|v| v.is_finite()),
                "nonfinite incremental logits"
            );
            Ok(logits)
        })();
        if result.is_err() {
            self.tokens.pop();
            for (state, mark) in self.states.iter_mut().zip(undo) {
                state.rewind(mark);
            }
        }
        result
    }
    /// Clear token, self-K/V, convolution and Engram history. Prepared immutable
    /// image memory is retained. A changed image requires a new session.
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.states = vec![LayerState::default(); 8];
    }
    /// Logical referenced FP32 activation payload. Prepared immutable cross K/V
    /// is shared across cloned candidate sessions. Excludes allocator capacity,
    /// vector headers, tokens, controls, weights and transactional step scratch.
    pub fn cache_bytes(&self) -> usize {
        self.cross.iter().map(CrossMemory::kv_bytes).sum::<usize>()
            + self.states.iter().map(LayerState::bytes).sum::<usize>()
    }
    /// Copied FP32 payload needed for the next failure-atomic step. This is
    /// bounded history, independent of context length after history fills.
    /// Excludes vector headers, allocator capacity and all other step scratch.
    pub fn transaction_bytes(&self) -> usize {
        self.states.iter().map(LayerState::undo_bytes).sum()
    }
    /// Greedy original-token generation from a nonempty prefix and fixed original
    /// output mask. EOS is returned in the sequence and stops generation. A token
    /// budget ending before EOS returns an unterminated prefix, not a valid form.
    /// The session must be empty. Ties select the lowest ID. The vocabulary/mask
    /// determines available region references. No reference IDs are synthesized.
    /// Rejects invalid masks, a non-original EOS, empty/big prefixes and context overflow before work.
    pub fn generate(
        &mut self,
        prefix: &[usize],
        allowed: &[bool],
        eos: usize,
        budget: usize,
    ) -> Result<Vec<usize>> {
        ensure!(
            self.tokens.is_empty()
                && !prefix.is_empty()
                && prefix.iter().all(|t| *t < 8299)
                && prefix.len().checked_add(budget).is_some_and(|n| n <= 1536)
                && allowed.len() == 8299
                && eos < 8299
                && allowed[eos]
                && budget > 0,
            "invalid generation request"
        );
        ensure!(
            eos == self.archive.vocabulary()?.eos,
            "EOS differs from original archive"
        );
        let mut logits = Vec::new();
        for &t in prefix {
            logits = self.step(t)?;
        }
        let mut generated = Vec::new();
        for _ in 0..budget {
            let id = (0..8299)
                .filter(|i| allowed[*i])
                .max_by(|a, b| logits[*a].total_cmp(&logits[*b]).then_with(|| b.cmp(a)))
                .ok_or_else(|| anyhow::anyhow!("empty generation mask"))?;
            generated.push(id);
            if id == eos {
                break;
            }
            logits = self.step(id)?;
        }
        Ok(generated)
    }
}
impl Archive<'_> {
    /// Read the semantic vocabulary from this same archive. This convenience
    /// method retains the pinned tokenizer identity checks of `Vocabulary`.
    pub fn vocabulary(&self) -> Result<Vocabulary> {
        Vocabulary::from_archive(self)
    }
}
