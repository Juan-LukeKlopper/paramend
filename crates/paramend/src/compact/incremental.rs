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
//! Request-local FP32 state for genuine one-token packed execution.
use super::{
    Archive, CrossMemory,
    decoder::{norm, sigmoid, softmax},
};
use anyhow::{Result, ensure};
use std::collections::VecDeque;

#[derive(Clone, Default)]
pub(super) struct LayerState {
    raw: [VecDeque<Vec<f32>>; 3],
    keys: Vec<f32>,
    values: Vec<f32>,
    engram: VecDeque<Vec<f32>>,
}
/// Append-only K/V needs length undo; bounded convolution histories need copies.
pub(super) struct LayerUndo {
    keys: usize,
    values: usize,
    raw: [VecDeque<Vec<f32>>; 3],
    engram: VecDeque<Vec<f32>>,
}
impl LayerState {
    pub(super) fn mark(&self) -> LayerUndo {
        LayerUndo {
            keys: self.keys.len(),
            values: self.values.len(),
            raw: self.raw.clone(),
            engram: self.engram.clone(),
        }
    }
    pub(super) fn rewind(&mut self, undo: LayerUndo) {
        self.keys.truncate(undo.keys);
        self.values.truncate(undo.values);
        self.raw = undo.raw;
        self.engram = undo.engram;
    }
    pub(super) fn undo_bytes(&self) -> usize {
        self.bytes() - (self.keys.len() + self.values.len()) * 4
    }
    pub(super) fn bytes(&self) -> usize {
        (self.keys.len()
            + self.values.len()
            + self
                .raw
                .iter()
                .flat_map(|q| q.iter())
                .map(Vec::len)
                .sum::<usize>()
            + self.engram.iter().map(Vec::len).sum::<usize>())
            * 4
    }
}
impl Archive<'_> {
    pub(super) fn incremental_layer(
        &self,
        layer: usize,
        tokens: &[usize],
        lanes: &[f32],
        state: &mut LayerState,
        cross: &CrossMemory<'_, '_>,
    ) -> Result<Vec<f32>> {
        // Routing is position-local. Give it one row, but retain full token
        // history for the original integer Engram hash.
        self.route(layer, &tokens[tokens.len() - 1..], lanes, |u| {
            let mut input = u.to_vec();
            let pos = tokens.len() - 1;
            if layer == 3 || layer == 7 {
                let b = if layer == 3 { 228 } else { 232 };
                let mut e = vec![0.; 512];
                for (oi, order) in [2, 3].iter().enumerate() {
                    for h in 0..2 {
                        if pos + 1 >= *order {
                            let row = (oi * 2 + h) * 18432
                                + crate::semantic_decoder::engram_index(tokens, pos, oi, *order, h);
                            e[(oi * 2 + h) * 128..(oi * 2 + h + 1) * 128]
                                .copy_from_slice(&self.cq_row(b, row)?);
                        }
                    }
                }
                let mut k = self.matvec(b + 1, &e)?;
                let mut x = u.to_vec();
                norm(&mut k, &[0.; 512]);
                norm(&mut x, &[0.; 512]);
                let alpha =
                    sigmoid(x.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / 512f32.sqrt());
                state.engram.push_front(self.matvec(b + 2, &e)?);
                state.engram.truncate(10);
                let taps = self.float_record(b + 3, &[4, 512])?;
                for tap in 0..4 {
                    if let Some(raw) = state.engram.get(3 * tap) {
                        for j in 0..512 {
                            input[j] += alpha * taps[tap * 512 + j] * raw[j];
                        }
                    }
                }
            }
            self.incremental_block(layer, pos, &input, state, cross)
        })
    }
    fn incremental_block(
        &self,
        layer: usize,
        pos: usize,
        input: &[f32],
        state: &mut LayerState,
        cross: &CrossMemory<'_, '_>,
    ) -> Result<Vec<f32>> {
        let b = 1 + 27 * layer;
        ensure!(
            state.keys.len() == pos * 96 && state.values.len() == pos * 128,
            "cache position differs"
        );
        let mut xn = input.to_vec();
        norm(&mut xn, &self.float_record(b, &[512])?);
        let mut qkv = Vec::new();
        for (i, dim) in [384, 96, 128].into_iter().enumerate() {
            let taps = self.float_record(b + 4 + i, &[3, dim])?;
            state.raw[i].push_front(self.matvec(b + 1 + i, &xn)?);
            state.raw[i].truncate(3);
            let mut out = vec![0.; dim];
            for (tap, raw) in state.raw[i].iter().enumerate() {
                for c in 0..dim {
                    out[c] += taps[tap * dim + c] * raw[c];
                }
            }
            if i < 2 {
                let gain = self.float_record(b + 7 + i, &[48])?;
                for h in out.chunks_exact_mut(48) {
                    norm(h, &gain);
                    for j in 0..24 {
                        let angle = pos as f32 / 100000f32.powf((2 * j) as f32 / 48.);
                        let (sn, cs) = angle.sin_cos();
                        let (a, z) = (h[j], h[j + 24]);
                        h[j] = a * cs - z * sn;
                        h[j + 24] = z * cs + a * sn;
                    }
                }
            }
            qkv.push(out);
        }
        state.keys.extend(&qkv[1]);
        state.values.extend(&qkv[2]);
        let mut attended = vec![0.; 512];
        let mut scores = vec![0.; pos + 1];
        for h in 0..8 {
            for (i, score) in scores.iter_mut().enumerate() {
                *score = (0..48)
                    .map(|j| qkv[0][h * 48 + j] * state.keys[i * 96 + (h / 4) * 48 + j])
                    .sum::<f32>()
                    / 48f32.sqrt();
            }
            softmax(&mut scores);
            for (i, score) in scores.iter().enumerate() {
                for j in 0..64 {
                    attended[h * 64 + j] += score * state.values[i * 128 + (h / 4) * 64 + j];
                }
            }
        }
        for (v, g) in attended.iter_mut().zip(self.matvec(b + 9, &xn)?) {
            *v *= sigmoid(g);
        }
        let mut x = self.matvec(b + 10, &attended)?;
        norm(&mut x, &self.float_record(b + 11, &[512])?);
        let residual = sigmoid(self.float_record(b + 12, &[1])?[0]);
        for (v, skip) in x.iter_mut().zip(input) {
            *v = skip + residual * *v;
        }
        let mut x = cross.execute(&x)?;
        let mut z = x.clone();
        norm(&mut z, &self.float_record(b + 13, &[512])?);
        for (v, d) in x.iter_mut().zip(self.kronecker_mlp(b, &z)?) {
            *v += d;
        }
        ensure!(
            x.iter().all(|v| v.is_finite()),
            "nonfinite incremental block"
        );
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn append_undo_restores_evicted_histories() {
        let mut state = LayerState {
            keys: vec![1.; 96 * 100],
            values: vec![2.; 128 * 100],
            raw: std::array::from_fn(|_| {
                VecDeque::from(std::array::from_fn::<_, 3, _>(|_| vec![3.; 128]))
            }),
            engram: VecDeque::from(std::array::from_fn::<_, 10, _>(|_| vec![4.; 512])),
        };
        let before = state.clone();
        let undo = state.mark();
        assert!(state.undo_bytes() < state.bytes());
        state.keys.extend([9.; 96]);
        state.values.extend([8.; 128]);
        for history in &mut state.raw {
            history.push_front(vec![7.; 128]);
            history.truncate(3);
        }
        state.engram.push_front(vec![6.; 512]);
        state.engram.truncate(10);
        state.rewind(undo);
        assert_eq!(state.keys, before.keys);
        assert_eq!(state.values, before.values);
        assert_eq!(state.raw, before.raw);
        assert_eq!(state.engram, before.engram);
    }
}
