//! What the tests of the encoder and of the head share: NVIDIA's values, the limits that go
//! with them, and the tiny networks of `fixtures/sortformer`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use ocelotl_kernels::encoder::PackedLinear;
use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};
use serde_json::Value;

use super::weights::Tensors;
use crate::embedding::Weights;

/// NeMo's values for every stage, and how far from them a right answer may be.
pub struct Reference {
    pub about: Value,
    pub stages: Vec<(String, usize, Vec<f32>)>,
}

impl Reference {
    pub fn read(folder: &Path, kind: &str) -> Self {
        let file = |end: &str| std::fs::read(folder.join(format!("{kind}.{end}"))).unwrap();
        let about: Value = serde_json::from_slice(&file("json")).unwrap();
        let values = floats(&file("f32"));
        let mut rest = values.as_slice();
        let stages = about["stages"].as_array().unwrap().iter().map(|stage| {
            let shape: Vec<usize> = serde_json::from_value(stage["shape"].clone()).unwrap();
            let (values, after) = rest.split_at(shape[0] * shape[1]);
            rest = after;
            (
                stage["name"].as_str().unwrap().into(),
                shape[1],
                values.to_vec(),
            )
        });
        let stages = stages.collect();
        assert!(rest.is_empty());
        Self { about, stages }
    }

    pub fn stage(&self, name: &str) -> (usize, &[f32]) {
        let stage = self.stages.iter().find(|s| s.0 == name).expect(name);
        (stage.1, &stage.2)
    }

    /// How far the furthest row of `got` and the middle one are from the reference, as
    /// parts of the row.
    pub fn distance(&self, name: &str, got: &[f32]) -> Distance {
        let (width, want) = self.stage(name);
        assert_eq!(got.len(), want.len(), "{name}");
        let length = |row: &mut dyn Iterator<Item = f64>| row.map(|x| x * x).sum::<f64>().sqrt();
        let rows = got.chunks_exact(width).zip(want.chunks_exact(width));
        let mut rows: Vec<f64> = rows
            .map(|(got, want)| {
                let mut off = got
                    .iter()
                    .zip(want)
                    .map(|(g, w)| f64::from(*g) - f64::from(*w));
                length(&mut off) / length(&mut want.iter().map(|w| f64::from(*w)))
            })
            .collect();
        // A NaN without a sign sorts last, so it is the furthest, and fails.
        rows.iter_mut().for_each(|d| *d = d.abs());
        rows.sort_by(f64::total_cmp);
        Distance {
            furthest: rows[rows.len() - 1],
            middle: rows[rows.len() / 2],
        }
    }

    /// Fails if `got` is past `limit`, and returns the larger part of it used.
    pub fn hold(&self, name: &str, got: &[f32], limit: Distance) -> f64 {
        let far = self.distance(name, got);
        let parts = [far.furthest / limit.furthest, far.middle / limit.middle];
        let Distance { furthest, middle } = limit;
        assert!(
            parts.iter().all(|p| *p <= 1.0),
            "{name}: {parts:.2?} of {furthest:.1e} for the furthest row and {middle:.1e} for the middle one"
        );
        parts[0].max(parts[1])
    }
}

/// Of a stage from its reference, for its furthest row and its middle one.
#[derive(Debug, Clone, Copy)]
pub struct Distance {
    pub furthest: f64,
    pub middle: f64,
}

impl Distance {
    /// A lone number is for the furthest row, and so for every row.
    pub fn read(limit: &Value) -> Self {
        let of = |row: &str| {
            limit
                .as_f64()
                .unwrap_or_else(|| limit[row].as_f64().unwrap())
        };
        Self {
            furthest: of("furthest"),
            middle: of("middle"),
        }
    }

    pub fn times(self, by: f64) -> Self {
        Self {
            furthest: self.furthest * by,
            middle: self.middle * by,
        }
    }

    pub fn or_less(self, other: Self) -> Self {
        Self {
            furthest: self.furthest.min(other.furthest),
            middle: self.middle.min(other.middle),
        }
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.chunks_exact(4);
    words
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/sortformer")
}

/// The weights of a tiny network, `kind.i8`. They are whole numbers times a power of two, so
/// Q8_0 holds the same values as f32. `rename` gives a tensor the name it has in the GGUF.
pub fn tiny_weights(
    about: &Value,
    kind: &str,
    eight_bit: bool,
    rename: impl Fn(&str) -> String,
) -> Tensors {
    let bytes = std::fs::read(fixtures().join(format!("{kind}.i8"))).unwrap();
    let mut rest = bytes.as_slice();
    let mut tensors = Tensors(BTreeMap::new());
    for tensor in about["weights"].as_array().unwrap() {
        let shape: Vec<usize> = serde_json::from_value(tensor["shape"].clone()).unwrap();
        let shift = tensor["shift"].as_u64().unwrap() as u16;
        let (whole, after) = rest.split_at(shape.iter().product());
        rest = after;
        let weights = if eight_bit && shape.len() == 2 && shape[1] % 32 == 0 {
            // 2^-shift in f16 is its exponent alone.
            let scale = ((15 - shift) << 10).to_le_bytes();
            let blocks = whole
                .chunks_exact(32)
                .flat_map(|q| [&scale[..], q].concat());
            Weights::Q8(blocks.collect())
        } else {
            let scale = 0.5_f32.powi(shift.into());
            Weights::F32(whole.iter().map(|b| f32::from(*b as i8) * scale).collect())
        };
        let name = rename(tensor["name"].as_str().unwrap());
        tensors.0.insert(name, weights);
    }
    assert!(rest.is_empty());
    tensors
}

pub fn in_f32(layer: &PackedLinear) -> PackedLinear {
    PackedLinear::new(
        &layer.to_out_by_in(),
        layer.in_features(),
        layer.out_features(),
    )
    .unwrap()
}

pub fn backends() -> Vec<CpuKernelBackend> {
    let modes = [
        CpuKernelMode::Scalar,
        CpuKernelMode::Optimized,
        CpuKernelMode::Avx2,
    ];
    // A host without AVX2 refuses the last.
    let backends = modes.map(|m| CpuKernelBackend::with_mode_and_threads(m, 4));
    backends.into_iter().filter_map(Result::ok).collect()
}

/// Says so if no path here rounds its inputs to 8 bits, because the tests then pass without
/// having tried it. Written past the test harness, which hides what a passing test prints.
pub fn warn_unless_rounded() {
    if !backends().iter().any(CpuKernelBackend::rounds_q8_inputs) {
        let line = "Sortformer: 8-bit inputs not tested on this CPU, it has no VNNI";
        writeln!(std::io::stderr(), "{line}").unwrap();
    }
}
