//! Sortformer's log-mel against NVIDIA's own code, on pieces of the recordings in
//! `fixtures/asr`.
//!
//! `fixtures/sortformer/README.md` says where the expected values come from. No
//! model file: its filterbank is built here and held to a fingerprint of the real one.

use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};
use ocelotl_models::audio::nemo::{HOP_LENGTH, N_FFT};
use ocelotl_models::sortformer::audio::{FrontEnd, MEL_BANDS};
use ocelotl_models::sortformer::weights::SortformerWeights;
use serde_json::Value;

fn read(path: &str) -> Vec<u8> {
    let path = format!("{}/../../fixtures/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn recording(name: &str) -> Vec<f32> {
    let wav = read(&format!("asr/{name}.wav"));
    let data = wav.windows(4).position(|w| w == b"data").unwrap() + 8;
    wav[data..]
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
        .collect()
}

/// To the nearest bfloat16, ties to even.
fn to_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let up = (bits & 0xFFFF) + ((bits >> 16) & 1) > 0x8000;
    f32::from_bits(((bits >> 16) + u32::from(up)) << 16)
}

/// The model file's filterbank: the Slaney table, rounded to bfloat16.
///
/// In f64, because [`ocelotl_models::audio::slaney_mel_filterbank`] is in f32 and a few
/// of its weights then round the other way.
fn filterbank() -> Vec<f32> {
    let step = 6.4_f64.ln() / 27.0;
    let to_hz = |mel: f64| match mel < 15.0 {
        true => mel * 200.0 / 3.0,
        false => 1_000.0 * ((mel - 15.0) * step).exp(),
    };
    let top = 15.0 + 8.0_f64.ln() / step;
    let edge = |i: usize| to_hz(top * i as f64 / (MEL_BANDS + 1) as f64);
    let mut table = Vec::new();
    for band in 0..MEL_BANDS {
        let (left, center, right) = (edge(band), edge(band + 1), edge(band + 2));
        for bin in 0..=N_FFT / 2 {
            let hz = bin as f64 * 16_000.0 / N_FFT as f64;
            let height = ((hz - left) / (center - left)).min((right - hz) / (right - center));
            table.push(to_bf16((height.max(0.0) * 2.0 / (right - left)) as f32));
        }
    }
    table
}

fn fnv1a(values: &[f32]) -> String {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes());
    let hash = bytes.fold(0xCBF2_9CE4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    });
    format!("{hash:016x}")
}

/// How far two right answers for one value may lie apart, `ln_mel` being one of them.
///
/// NeMo works in f32 and ocelotl in f64 up to the log, so this is NeMo's rounding.
/// It was derived before the values were first compared. With `e` = 2^-23:
///
/// - An FFT in floating point has an error of about `e log2(512)` of the length of
///   its input, spread over the bins. Taken per bin and per frame,
///   `d = 9 e |frame|`, where the window only shortens the frame.
/// - An amplitude off by `d` moves its power `P` by at most `2 d sqrt(P) + d^2`. Over a
///   band of weights `w` that is at most `2 d sqrt(E sum(w)) + d^2 sum(w)` of its energy
///   `E`, by Cauchy-Schwarz.
/// - Squaring, the square root NeMo takes and squares again, and the sum add a few
///   roundings of `E` itself: `8 e E`.
/// - The log divides all that by `E + 2^-24`, and rounds its own result.
fn allowed(ln_mel: f32, frame: &[f32], weight: f64) -> f64 {
    let e = f64::from(f32::EPSILON);
    let guard = 2.0_f64.powi(-24);
    let length = frame
        .iter()
        .map(|x| f64::from(*x).powi(2))
        .sum::<f64>()
        .sqrt();
    let d = 9.0 * e * length;
    let with_guard = f64::from(ln_mel).exp();
    let energy = (with_guard - guard).max(0.0);
    let energy_error = 2.0 * d * (energy * weight).sqrt() + d * d * weight + 8.0 * e * energy;
    energy_error / with_guard + 2.0 * e * f64::from(ln_mel.abs())
}

/// Ties the table built here to the real file, by value and not by fingerprint.
#[test]
#[ignore = "requires OCELOTL_SORTFORMER_GGUF"]
fn sortformer_filterbank_is_the_files() {
    let path = std::env::var("OCELOTL_SORTFORMER_GGUF").expect("OCELOTL_SORTFORMER_GGUF");
    let weights = SortformerWeights::from_gguf(path.as_ref()).unwrap();
    assert!(weights.filterbank == filterbank());
    FrontEnd::new(&weights.filterbank).unwrap();
}

#[test]
fn the_log_mel_is_nemos() {
    let fixture: Value = serde_json::from_slice(&read("sortformer/front_end.json")).unwrap();
    let mut expected = read("sortformer/front_end.f32")
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>()
        .into_iter();
    let bank = filterbank();
    assert_eq!(
        fnv1a(&bank),
        fixture["filterbank_fnv1a"].as_str().unwrap(),
        "not the filterbank of the model file"
    );
    let weights: Vec<f64> = bank
        .chunks_exact(N_FFT / 2 + 1)
        .map(|band| band.iter().map(|w| f64::from(*w)).sum())
        .collect();
    let front_end = FrontEnd::new(&bank).unwrap();
    let threads = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, 4).unwrap();

    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let number = |key: &str| case[key].as_u64().unwrap() as usize;
        let (start, samples) = (number("start"), number("samples"));
        let audio = &recording(case["recording"].as_str().unwrap())[start..start + samples];

        let got = front_end
            .log_mel(audio, &CpuKernelBackend::scalar())
            .unwrap();
        assert_eq!(got.frames, number("frames"), "{name}: frames");
        assert_eq!(got.values.len(), got.frames * MEL_BANDS, "{name}");
        assert_eq!(
            got,
            front_end.log_mel(audio, &threads).unwrap(),
            "{name}: on 4 threads"
        );

        // What a frame sees: the emphasized audio, with silence around it.
        let mut heard = vec![0.0; N_FFT / 2];
        heard.push(audio[0]);
        heard.extend(audio.windows(2).map(|x| x[1] - 0.97 * x[0]));
        heard.resize(samples + N_FFT, 0.0);

        let mut nearest_limit = (0.0_f64, String::new());
        let mut worst = 0.0_f64;
        for (at, got) in got.values.iter().enumerate() {
            let want = expected.next().unwrap();
            let (frame, band) = (at / MEL_BANDS, at % MEL_BANDS);
            let frame_audio = &heard[frame * HOP_LENGTH..][..N_FFT];
            let off = f64::from((got - want).abs());
            let part = off / allowed(want, frame_audio, weights[band]);
            assert!(part.is_finite(), "{name}: frame {frame}, band {band}");
            worst = worst.max(off);
            if part > nearest_limit.0 {
                let place = format!("frame {frame}, band {band}: {got} for {want}");
                nearest_limit = (part, place);
            }
        }
        eprintln!(
            "SORTFORMER_MEL {name}: {} frames, largest difference {worst:.1e}, at most {:.2} of what is allowed",
            got.frames, nearest_limit.0
        );
        assert!(
            nearest_limit.0 <= 1.0,
            "{name}: {:.1} times what is allowed at {}",
            nearest_limit.0,
            nearest_limit.1
        );
    }
    assert!(expected.next().is_none(), "expected values left over");
}
