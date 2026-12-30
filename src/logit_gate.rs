//! The logit gate: a model's logits over a corpus, against llama.cpp's on the CPU, must
//! be no further off than llama.cpp's own on CUDA are. The limits are in fixtures measured
//! on llama.cpp alone, one set a model file, before ocelotl ran
//! (`docs/validation/parity.md`).
//!
//! Test-only. A model's own tests call [`judge_logits_against_llama_cpp_cpu`]; the opt-in
//! tests here work on the files that the environment names.

use std::fs;
use std::path::{Path, PathBuf};

use ocelotl_core::TokenId;
use ocelotl_loader::{GgufMetadataValue, inspect_gguf, inspect_gguf_tokenizer};

mod confident;
mod kld;

/// A model file with limits of its own. Limits belong to a file, not to a model: another
/// quantization has other noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GatedFile {
    Gemma4Q4KM,
    Gemma4Q8_0,
    Qwen35Q4KM,
}

impl GatedFile {
    pub(crate) const ALL: [Self; 3] = [Self::Gemma4Q4KM, Self::Gemma4Q8_0, Self::Qwen35Q4KM];
    pub(crate) const GEMMA4: [Self; 2] = [Self::Gemma4Q4KM, Self::Gemma4Q8_0];

    /// The file's name as published, which its fixtures repeat.
    pub(crate) fn artifact(self) -> &'static str {
        match self {
            Self::Gemma4Q4KM => "gemma-4-E4B-it-Q4_K_M.gguf",
            Self::Gemma4Q8_0 => "gemma-4-E4B-it-Q8_0.gguf",
            Self::Qwen35Q4KM => "Qwen3.5-2B-Q4_K_M.gguf",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Gemma4Q4KM | Self::Qwen35Q4KM => "q4_k_m",
            Self::Gemma4Q8_0 => "q8_0",
        }
    }

    /// The architecture as the GGUF spells it: also the fixtures' folder and, in capitals,
    /// the middle of the names in the environment.
    fn architecture(self) -> &'static str {
        match self {
            Self::Gemma4Q4KM | Self::Gemma4Q8_0 => "gemma4",
            Self::Qwen35Q4KM => "qwen35",
        }
    }

    /// `OCELOTL_<ARCHITECTURE>_<name>`, for example `OCELOTL_QWEN35_KLD_BASE_PATH`.
    fn variable(self, name: &str) -> String {
        format!("OCELOTL_{}_{name}", self.architecture().to_uppercase())
    }

    fn path(self, name: &str) -> PathBuf {
        let variable = self.variable(name);
        let path = std::env::var(&variable);
        PathBuf::from(path.unwrap_or_else(|_| {
            panic!("set {variable}; see docs/artifact-preparation.md");
        }))
    }

    /// From what the GGUF says of itself: architecture, layers and `general.file_type`.
    pub(crate) fn of_model(path: &Path) -> Self {
        let manifest = inspect_gguf(path).expect("the model must inspect");
        let architecture = match manifest.metadata_value("general.architecture") {
            Some(GgufMetadataValue::String(name)) => name.clone(),
            other => panic!("{}: architecture {other:?}", path.display()),
        };
        let number = |key: &str| match manifest.metadata_value(key) {
            Some(GgufMetadataValue::U32(value)) => *value,
            other => panic!("{}: {key} is {other:?}", path.display()),
        };
        let blocks = number(&format!("{architecture}.block_count"));
        let width = number(&format!("{architecture}.embedding_length"));
        let file_type = number("general.file_type");
        match (architecture.as_str(), blocks, width, file_type) {
            ("gemma4", 42, 2560, 15) => Self::Gemma4Q4KM,
            ("gemma4", 42, 2560, 7) => Self::Gemma4Q8_0,
            ("qwen35", 24, 2048, 15) => Self::Qwen35Q4KM,
            other => panic!("{}: no limits for {other:?}", path.display()),
        }
    }

    /// The file the environment names, for a test that serves them all: the one
    /// architecture that has `<name>` set.
    fn named_by(name: &str) -> (Self, PathBuf) {
        let mut set = [Self::Gemma4Q4KM, Self::Qwen35Q4KM]
            .into_iter()
            .filter(|file| std::env::var(file.variable(name)).is_ok());
        let one = set
            .next()
            .unwrap_or_else(|| panic!("no OCELOTL_*_{name} is set"));
        assert!(
            set.next().is_none(),
            "OCELOTL_*_{name} is set for two models"
        );
        let model = one.path("GGUF_PATH");
        (Self::of_model(&model), model)
    }
}

/// `fixtures/<architecture>/<kind>_<quantization>.json`. Refuses a fixture measured on
/// another file than this one.
pub(crate) fn load_gate_fixture(kind: &str, file: GatedFile) -> serde_json::Value {
    let name = format!("{}/{kind}_{}.json", file.architecture(), file.label());
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(&name);
    let fixture: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&path).unwrap_or_else(|err| panic!("{name} must read: {err}")),
    )
    .unwrap_or_else(|err| panic!("{name} must parse: {err}"));
    let measured_on = fixture
        .get("model")
        .or_else(|| fixture.get("artifact"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("{name} must name the artifact it was measured on"));
    assert_eq!(
        measured_on,
        file.artifact(),
        "{name} was measured on {measured_on}; refusing it for {}",
        file.artifact()
    );
    fixture
}

fn fixture_f64(value: &serde_json::Value, pointer: &str) -> f64 {
    value
        .pointer(pointer)
        .and_then(serde_json::Value::as_f64)
        .unwrap_or_else(|| panic!("noise floor fixture must have number {pointer}"))
}

/// Score `forward`'s logits for every chunk of the corpus and hold them to
/// the gate. `forward(tokens, first)` returns the logits of positions
/// `first..tokens.len()`.
pub(crate) fn judge_logits_against_llama_cpp_cpu(
    model_path: &Path,
    run: serde_json::Value,
    forward: impl Fn(&[TokenId], usize) -> Vec<f32>,
) {
    let file = GatedFile::of_model(model_path);
    eprintln!("gate: {} against its own fixtures", file.artifact());
    let floor = load_gate_fixture("noise_floor", file);
    let metadata = inspect_gguf_tokenizer(model_path).expect("tokenizer metadata must read");
    let mut reader =
        kld::KldBaseReader::open(&file.path("KLD_BASE_PATH")).expect("kld base file must open");
    let header = reader.header().clone();
    assert_eq!(metadata.token_count(), header.n_vocab);
    // llama.cpp puts BOS over each chunk's first token if the model asks for one.
    let bos = match metadata.add_bos_token {
        Some(true) => Some(metadata.bos_token_id.expect("add_bos_token needs a token")),
        Some(false) | None => None,
    };
    if let Some(bos) = bos {
        assert_eq!(
            header.tokens[0], bos,
            "llama.cpp tokenized the corpus with BOS"
        );
    }

    let first = header.first_scored_position();
    let scored = header.scored_per_chunk();
    let record_len = header.record_len();
    let vocab = header.n_vocab;
    let chunk_limit = std::env::var(file.variable("KLD_CHUNKS"))
        .ok()
        .map(|v| {
            v.parse::<usize>()
                .expect("OCELOTL_*_KLD_CHUNKS must be a count")
        })
        .unwrap_or(header.n_chunk);
    let mut scores = Vec::with_capacity(header.n_chunk * scored);
    let mut fingerprints = Vec::new();
    // CPU's top-1 lead at every position where ocelotl's top-1 differs.
    let mut flip_leads = Vec::new();
    let mut positions_csv =
        String::from("chunk,position,target,cpu_top1,cpu_lead_nats,ocelotl_top1,kld\n");
    let mut chunk = 0;
    while chunk < chunk_limit {
        let Some(records) = reader.next_chunk().expect("kld chunk must read") else {
            break;
        };
        let started = std::time::Instant::now();
        let chunk_tokens = header.chunk_tokens(chunk);
        let mut tokens: Vec<TokenId> = chunk_tokens.iter().map(|&t| TokenId(t)).collect();
        if let Some(bos) = bos {
            tokens[0] = TokenId(bos);
        }
        let logits = forward(&tokens, first);
        let forward_seconds = started.elapsed().as_secs_f64();
        for (row, record) in records.chunks_exact(record_len).enumerate() {
            let target = chunk_tokens[first + row + 1] as usize;
            let row_logits = &logits[row * vocab..(row + 1) * vocab];
            let score = kld::score_token(row_logits, record, target);
            let (cpu_top, cpu_lead) = confident::record_top1_lead(record, vocab);
            if !score.same_top {
                flip_leads.push(cpu_lead);
            }
            positions_csv.push_str(&format!(
                "{chunk},{},{target},{cpu_top},{cpu_lead},{},{}\n",
                first + row,
                argmax_first(row_logits),
                score.kld
            ));
            scores.push(score);
        }
        let so_far = kld::summarize(&scores);
        let fingerprint = logits_fingerprint(&logits);
        fingerprints.push(format!("{fingerprint:016x}"));
        eprintln!(
            "chunk {:2}/{}: {:.3}s  logits fnv1a64 {fingerprint:016x}  mean KLD {:.6}  max KLD {:.6}  top-1 {:.3}%  PPL {:.4}",
            chunk + 1,
            header.n_chunk,
            forward_seconds,
            so_far.mean_kld,
            so_far.max_kld,
            100.0 * so_far.same_top,
            so_far.ppl
        );
        chunk += 1;
    }

    let s = kld::summarize(&scores);
    if let Ok(path) = std::env::var(file.variable("KLD_POSITIONS")) {
        fs::write(&path, &positions_csv).expect("per-position data must write");
    }
    let confident_fixture = load_gate_fixture("confident_disagreement", file);
    let verdict = judge_gate(file, &s, &flip_leads);
    let report = serde_json::json!({
        "model": file.artifact(),
        "chunks": chunk,
        "run": run,
        "logits_fnv1a64": fingerprints,
        "scored_tokens": s.count,
        "mean_kld": s.mean_kld,
        "median_kld": s.median_kld,
        "p99_kld": s.p99_kld,
        "p999_kld": s.p999_kld,
        "max_kld": s.max_kld,
        "top1_agreement_pct": 100.0 * s.same_top,
        "mean_ppl": s.ppl,
        "mean_ppl_base": s.ppl_base,
        "confident_disagreement": verdict.confident_rows,
        "ocelotl_disagreements": flip_leads.len(),
        "cuda_disagreements": verdict.cuda_disagreements,
        "allowed_disagreements": verdict.allowed_disagreements,
        "ocelotl_max_flipped_lead_nats_information_only":
            flip_leads.iter().copied().fold(0.0_f64, f64::max),
        "cuda_max_flipped_lead_nats_information_only":
            confident_fixture["cuda_max_flipped_lead_nats_information_only"],
    });
    eprintln!("{}", serde_json::to_string_pretty(&report).unwrap());
    if let Ok(path) = std::env::var(file.variable("KLD_REPORT")) {
        fs::write(&path, serde_json::to_string_pretty(&report).unwrap())
            .expect("KLD report must write");
    }

    assert_eq!(
        s.count,
        floor["scored_tokens"].as_u64().unwrap() as usize,
        "the gate is defined on the whole corpus; OCELOTL_*_KLD_CHUNKS is for diagnosis only"
    );
    assert!(
        verdict.failures.is_empty(),
        "outside the llama.cpp noise floor: {:?}",
        verdict.failures
    );
}

struct GateVerdict {
    confident_rows: Vec<serde_json::Value>,
    cuda_disagreements: usize,
    allowed_disagreements: f64,
    failures: Vec<String>,
}

/// The whole gate's verdict on one run, for the live gate and for
/// re-scoring a saved one. `flip_leads` holds CPU's top-1 lead at every
/// position where ocelotl's top-1 differs, so its length is ocelotl's
/// top-1 disagreement count.
fn judge_gate(file: GatedFile, s: &kld::KldSummary, flip_leads: &[f64]) -> GateVerdict {
    let floor = load_gate_fixture("noise_floor", file);
    let confident_fixture = load_gate_fixture("confident_disagreement", file);
    let mut failures = Vec::new();
    for (metric, value) in [
        ("mean_kld", s.mean_kld),
        ("p99_kld", s.p99_kld),
        ("max_kld", s.max_kld),
    ] {
        let cuda = fixture_f64(&floor, &format!("/cuda_vs_cpu/{metric}"));
        if value > cuda {
            failures.push(format!("{metric} {value:.6} > noise pair {cuda:.6}"));
        }
    }
    // Top-1: a disagreement count, with the confident rule's own margin.
    let cuda_disagreements = confident_fixture["cuda_disagreements"]
        .as_u64()
        .expect("cuda_disagreements") as usize;
    let allowed_disagreements = confident::allowed(cuda_disagreements);
    if flip_leads.len() as f64 > allowed_disagreements {
        failures.push(format!(
            "top-1 disagreements: {} > allowed {allowed_disagreements:.1} (CUDA {cuda_disagreements})",
            flip_leads.len()
        ));
    }
    let mut confident_rows = Vec::new();
    for t in confident_fixture["thresholds"]
        .as_array()
        .expect("thresholds")
    {
        let x = t["cpu_lead_nats"].as_f64().expect("cpu_lead_nats");
        let allowed = t["allowed"].as_f64().expect("allowed");
        let count = confident::count_above(flip_leads, x);
        let within = count as f64 <= allowed;
        if !within {
            failures.push(format!(
                "confident disagreements above p{} ({x:.4} nats): {count} > allowed {allowed:.1} (CUDA {})",
                t["percentile"], t["cuda_count"]
            ));
        }
        confident_rows.push(serde_json::json!({
            "percentile": t["percentile"],
            "cpu_lead_nats": x,
            "ocelotl_count": count,
            "cuda_count": t["cuda_count"],
            "allowed": allowed,
            "within": within,
        }));
    }
    GateVerdict {
        confident_rows,
        cuda_disagreements,
        allowed_disagreements,
        failures,
    }
}

pub(crate) fn argmax_first(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate().skip(1) {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// FNV-1a 64 over the logits' bit patterns: equal fingerprints across two
/// runs mean bit-identical logits (barring a 64-bit collision), and any
/// single changed bit changes it.
pub(crate) fn logits_fingerprint(logits: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in logits {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen3.5-2B on the CPU against llama.cpp's.
    #[test]
    #[ignore = "requires OCELOTL_QWEN35_GGUF_PATH and its OCELOTL_QWEN35_KLD_BASE_PATH; see docs/artifact-preparation.md"]
    fn local_qwen35_kld_against_llama_cpp_cpu_is_within_the_cuda_noise_floor() {
        use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};
        use ocelotl_models::qwen::Qwen35Model;

        let path = GatedFile::Qwen35Q4KM.path("GGUF_PATH");
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let kernels = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads);
        let kernels = std::sync::Arc::new(kernels.expect("a CPU backend"));
        let model = Qwen35Model::load(&path, kernels).expect("the model must load");
        judge_logits_against_llama_cpp_cpu(
            &path,
            serde_json::json!({ "backend": "cpu", "threads": threads }),
            |tokens, first| {
                let state = &mut model.new_state();
                model
                    .extend(state, tokens, first)
                    .expect("the chunk must run")
            },
        );
    }

    /// The same gate, limits included, on the GPU. It lets a 2% error in every DeltaNet
    /// layer through, so the layer check (`crates/models/tests/qwen35_device.rs`) must
    /// pass first.
    #[cfg(any(
        feature = "cubecl-wgpu",
        feature = "cubecl-cuda",
        feature = "cubecl-hip"
    ))]
    #[test]
    #[ignore = "requires a GPU, OCELOTL_QWEN35_GGUF_PATH and its OCELOTL_QWEN35_KLD_BASE_PATH; see docs/artifact-preparation.md"]
    fn local_qwen35_gpu_kld_against_llama_cpp_cpu_is_within_the_cuda_noise_floor() {
        use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend};
        use ocelotl_models::qwen::{Qwen35DeviceModel, Qwen35Model};

        let path = GatedFile::Qwen35Q4KM.path("GGUF_PATH");
        let kernels = std::sync::Arc::new(CpuKernelBackend::scalar());
        let model = Qwen35Model::load(&path, kernels).expect("the model must load");
        let model = Qwen35DeviceModel::place(model, CubeClKernelBackend::new_gpu(0))
            .expect("the weights must place");
        judge_logits_against_llama_cpp_cpu(
            &path,
            serde_json::json!({ "backend": "gpu" }),
            |tokens, first| {
                let state = &mut model.new_state(tokens.len()).expect("a state");
                model
                    .extend(state, tokens, first)
                    .expect("the chunk must run")
            },
        );
    }

    #[test]
    fn confident_disagreement_fixtures_follow_their_rule() {
        for file in GatedFile::ALL {
            confident_disagreement_fixture_follows_its_rule(file);
        }
    }

    fn confident_disagreement_fixture_follows_its_rule(file: GatedFile) {
        let fixture = load_gate_fixture("confident_disagreement", file);
        let floor = load_gate_fixture("noise_floor", file);
        assert_eq!(fixture["scored_tokens"], floor["scored_tokens"]);
        // The stored records reproduce llama.cpp's printed CUDA top-1 rate.
        let from_records = fixture["cuda_top1_agreement_pct_from_stored_records"]
            .as_f64()
            .unwrap();
        let printed = fixture_f64(&floor, "/cuda_vs_cpu/top1_agreement_pct");
        assert!(
            (from_records - printed).abs() < 5e-4,
            "{from_records} vs {printed}"
        );
        let c = fixture["cuda_disagreements"].as_u64().unwrap() as f64;
        let tokens = fixture["scored_tokens"].as_u64().unwrap() as f64;
        assert!(
            (100.0 * (1.0 - c / tokens) - from_records).abs() < 1e-9,
            "cuda_disagreements must be the count behind the agreement rate"
        );
        let thresholds = fixture["thresholds"].as_array().unwrap();
        let percentiles: Vec<u64> = thresholds
            .iter()
            .map(|t| t["percentile"].as_u64().unwrap())
            .collect();
        assert_eq!(
            percentiles,
            confident::GRID_PERCENTILES.map(u64::from).to_vec()
        );
        let mut previous = 0.0;
        for t in thresholds {
            let x = t["cpu_lead_nats"].as_f64().unwrap();
            assert!(x > previous, "thresholds rise with the percentile");
            previous = x;
            let c = t["cuda_count"].as_u64().unwrap() as usize;
            assert_eq!(t["allowed"].as_f64().unwrap(), confident::allowed(c));
        }
    }

    #[test]
    fn noise_floor_fixtures_name_their_gate_metrics() {
        for file in GatedFile::ALL {
            noise_floor_fixture_names_its_gate_metrics(file);
        }
    }

    fn noise_floor_fixture_names_its_gate_metrics(file: GatedFile) {
        let floor = load_gate_fixture("noise_floor", file);
        assert_eq!(floor["scored_tokens"], 16 * (1024 - 1 - 512));
        for metric in ["mean_kld", "p99_kld", "max_kld", "top1_agreement_pct"] {
            let cuda = fixture_f64(&floor, &format!("/cuda_vs_cpu/{metric}"));
            let control = fixture_f64(&floor, &format!("/cpu_vs_cpu_control/{metric}"));
            if metric == "top1_agreement_pct" {
                assert!(
                    cuda < control,
                    "{metric}: noise pair must be worse than the control"
                );
            } else {
                assert!(
                    cuda > control,
                    "{metric}: noise pair must be worse than the control"
                );
            }
        }
    }

    /// Top-1 disagreements are allowed up to CUDA's count for the same upload
    /// plus two counting standard deviations, and no further: the last
    /// allowed count passes and the next one fails, per upload.
    #[test]
    fn top1_rule_allows_cudas_count_plus_two_sigma_per_upload() {
        for (file, last_allowed) in [(GatedFile::Gemma4Q4KM, 564), (GatedFile::Gemma4Q8_0, 229)] {
            let perfect_kld = kld::summarize(&[kld::TokenScore {
                kld: 0.0,
                same_top: true,
                nll: 0.0,
                nll_base: 0.0,
            }]);
            // Zero leads: no disagreement is a confident one.
            let at = judge_gate(file, &perfect_kld, &vec![0.0; last_allowed]);
            assert!(
                at.failures.is_empty(),
                "{file:?}: {last_allowed} disagreements must pass: {:?}",
                at.failures
            );
            let over = judge_gate(file, &perfect_kld, &vec![0.0; last_allowed + 1]);
            assert!(
                over.failures.len() == 1 && over.failures[0].starts_with("top-1 disagreements:"),
                "{file:?}: {} disagreements must fail on top-1 alone: {:?}",
                last_allowed + 1,
                over.failures
            );
        }
    }

    #[test]
    fn logits_fingerprint_is_fnv1a_and_sees_one_ulp() {
        // FNV-1a 64 of the empty input is the offset basis.
        assert_eq!(logits_fingerprint(&[]), 0xcbf2_9ce4_8422_2325);
        // FNV-1a 64 of the four bytes 00 00 80 3f (1.0f32, little-endian).
        let mut want = 0xcbf2_9ce4_8422_2325_u64;
        for byte in [0x00_u8, 0x00, 0x80, 0x3f] {
            want = (want ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert_eq!(logits_fingerprint(&[1.0]), want);
        let one_ulp_up = f32::from_bits(1.0_f32.to_bits() + 1);
        assert_ne!(
            logits_fingerprint(&[1.0, 2.0]),
            logits_fingerprint(&[one_ulp_up, 2.0])
        );
    }

    /// Builds `confident_disagreement_<quantization>.json` from the
    /// llama.cpp CPU base file and a llama.cpp CUDA base file written over the
    /// same corpus (`llama-perplexity -ngl 99 --kl-divergence-base`), for the
    /// model whose `OCELOTL_*_KLD_CUDA_BASE_PATH` is set. Nothing in it comes
    /// from ocelotl.
    #[test]
    #[ignore = "requires the llama.cpp CPU and CUDA KLD base files; see docs/artifact-preparation.md"]
    fn local_confident_disagreement_thresholds_from_llama_cpp_cuda() {
        let (file, _) = GatedFile::named_by("KLD_CUDA_BASE_PATH");
        let open = |name: &str| kld::KldBaseReader::open(&file.path(name)).expect("a base file");
        let mut cpu = open("KLD_BASE_PATH");
        let mut cuda = open("KLD_CUDA_BASE_PATH");
        let header = cpu.header().clone();
        let cuda_header = cuda.header().clone();
        assert_eq!(
            (header.n_ctx, header.n_vocab, header.n_chunk),
            (cuda_header.n_ctx, cuda_header.n_vocab, cuda_header.n_chunk),
            "the two base files must cover the same corpus"
        );
        assert_eq!(
            header.tokens, cuda_header.tokens,
            "same tokens on both backends"
        );
        let record_len = header.record_len();
        let mut positions = 0_usize;
        let mut flip_leads = Vec::new();
        while let Some(cpu_chunk) = cpu.next_chunk().expect("CPU chunk") {
            let cuda_chunk = cuda.next_chunk().expect("CUDA chunk").expect("CUDA chunk");
            for (c, g) in cpu_chunk
                .chunks_exact(record_len)
                .zip(cuda_chunk.chunks_exact(record_len))
            {
                positions += 1;
                let (cpu_top, cpu_lead) = confident::record_top1_lead(c, header.n_vocab);
                let (cuda_top, _) = confident::record_top1_lead(g, header.n_vocab);
                if cpu_top != cuda_top {
                    flip_leads.push(cpu_lead);
                }
            }
        }
        assert!(cuda.next_chunk().expect("CUDA end").is_none());
        let floor = load_gate_fixture("noise_floor", file);
        assert_eq!(
            positions as u64,
            floor["scored_tokens"].as_u64().unwrap(),
            "every scored position, once"
        );
        let same_top_pct = 100.0 * (positions - flip_leads.len()) as f64 / positions as f64;
        let thresholds = confident::thresholds_from_cuda(&flip_leads);
        let max_flipped_lead = flip_leads.iter().copied().fold(0.0_f64, f64::max);
        let fixture = serde_json::json!({
            "fixture_version": 1,
            "name": format!("{}_{}_confident_disagreement", file.architecture(), file.label()),
            "model": file.artifact(),
            "source": format!("llama.cpp b11606 CPU --kl-divergence-base (reference) and CUDA 13.4 -ngl 99 --kl-divergence-base, same corpus, chunks and settings as noise_floor_{}.json; top-1 and lead read from the stored 16-bit log-probabilities", file.label()),
            "rule": "At each threshold X, the judged backend's count of positions where its top-1 differs from llama.cpp CPU's and CPU's top-1 lead exceeds X must be at most cuda_count + 2*sqrt(cuda_count). X is a percentile of CPU's lead over the positions where llama.cpp CUDA's top-1 differs. The percentile grid and the 2-sigma margin are chosen, not measured.",
            "scored_tokens": positions,
            "cuda_disagreements": flip_leads.len(),
            "cuda_top1_agreement_pct_from_stored_records": same_top_pct,
            "cuda_max_flipped_lead_nats_information_only": max_flipped_lead,
            "thresholds": thresholds.iter().map(|t| serde_json::json!({
                "percentile": t.percentile,
                "cpu_lead_nats": t.lead_nats,
                "cuda_count": t.cuda_count,
                "allowed": t.allowed,
            })).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&fixture).unwrap();
        eprintln!("{text}");
        eprintln!(
            "CUDA top-1 agreement from stored records {same_top_pct:.3}%, llama.cpp printed {:.3}%",
            fixture_f64(&floor, "/cuda_vs_cpu/top1_agreement_pct")
        );
        if let Ok(out) = std::env::var(file.variable("CONFIDENT_FIXTURE_OUT")) {
            fs::write(out, text + "\n").expect("fixture must write");
        }
    }

    /// llama.cpp CUDA scored against llama.cpp CPU with the same scoring code
    /// ocelotl is judged by, per chunk: CUDA's stored log-probabilities stand
    /// in for its logits. Gives a like-for-like noise reference for a partial
    /// run (chunk 1 is an easier stretch than the whole corpus), and its
    /// all-chunk numbers check the method against llama.cpp's printed ones.
    #[test]
    #[ignore = "requires the llama.cpp CPU and CUDA KLD base files; see docs/artifact-preparation.md"]
    fn local_llama_cpp_cuda_kld_per_chunk_from_base_files() {
        let (file, _) = GatedFile::named_by("KLD_CUDA_BASE_PATH");
        let open = |name: &str| kld::KldBaseReader::open(&file.path(name)).expect("a base file");
        let mut cpu = open("KLD_BASE_PATH");
        let mut cuda = open("KLD_CUDA_BASE_PATH");
        let header = cpu.header().clone();
        assert_eq!(header.tokens, cuda.header().tokens, "same corpus");
        let (record_len, vocab, first) = (
            header.record_len(),
            header.n_vocab,
            header.first_scored_position(),
        );
        let mut all = Vec::new();
        let mut chunk = 0;
        while let Some(cpu_chunk) = cpu.next_chunk().expect("CPU chunk") {
            let cuda_chunk = cuda.next_chunk().expect("CUDA chunk").expect("CUDA chunk");
            let tokens = header.chunk_tokens(chunk);
            let mut scores = Vec::new();
            for (row, (c, g)) in cpu_chunk
                .chunks_exact(record_len)
                .zip(cuda_chunk.chunks_exact(record_len))
                .enumerate()
            {
                let logprobs = kld::decode_base_record(g, vocab);
                let target = tokens[first + row + 1] as usize;
                scores.push(kld::score_token(&logprobs, c, target));
            }
            let s = kld::summarize(&scores);
            eprintln!(
                "CUDA chunk {:2}: mean KLD {:.6}  p99 {:.6}  max {:.6}  top-1 {:.3}%",
                chunk + 1,
                s.mean_kld,
                s.p99_kld,
                s.max_kld,
                100.0 * s.same_top
            );
            all.extend(scores);
            chunk += 1;
        }
        let s = kld::summarize(&all);
        eprintln!(
            "CUDA all {chunk} chunks: mean KLD {:.6}  p99 {:.6}  max {:.6}  top-1 {:.3}%",
            s.mean_kld,
            s.p99_kld,
            s.max_kld,
            100.0 * s.same_top
        );
    }

    /// The decoder reads llama.cpp's base file the way llama.cpp does: the
    /// perplexity it decodes from the stored log-probs equals the
    /// `Mean PPL(base)` llama.cpp printed for the same file.
    #[test]
    #[ignore = "requires one OCELOTL_*_KLD_BASE_PATH (about 4 GB) and its model at OCELOTL_*_GGUF_PATH"]
    fn local_kld_base_decodes_to_llama_cpp_mean_ppl_base() {
        let (file, _) = GatedFile::named_by("KLD_BASE_PATH");
        let floor = load_gate_fixture("noise_floor", file);
        let mut reader =
            kld::KldBaseReader::open(&file.path("KLD_BASE_PATH")).expect("kld base file must open");
        let header = reader.header().clone();
        assert_eq!(header.n_ctx, 1024);
        assert_eq!(header.n_chunk, 16);
        let first = header.first_scored_position();
        let record_len = header.record_len();
        let mut nll_sum = 0.0_f64;
        let mut count = 0_usize;
        let mut chunk = 0;
        while let Some(records) = reader.next_chunk().expect("kld chunk must read") {
            let tokens = header.chunk_tokens(chunk);
            for (row, record) in records.chunks_exact(record_len).enumerate() {
                let target = tokens[first + row + 1] as usize;
                nll_sum += kld::base_nll(record, target);
                count += 1;
            }
            chunk += 1;
        }
        assert_eq!(count, floor["scored_tokens"].as_u64().unwrap() as usize);
        let ppl_base = (nll_sum / count as f64).exp();
        let expected = fixture_f64(&floor, "/base_file/mean_ppl_base");
        assert!(
            (ppl_base - expected).abs() < 5.0e-6 * expected,
            "decoded Mean PPL(base) {ppl_base} != llama.cpp {expected}"
        );
    }

    /// Judges a finished gate run again from its saved report and
    /// per-position CSV, without the model: for a change to the rules, not to
    /// the numbers. Every gated statistic is recomputed from the CSV and must
    /// equal the report's.
    #[test]
    #[ignore = "requires OCELOTL_*_KLD_REPORT and OCELOTL_*_KLD_POSITIONS from a finished gate run"]
    fn local_rescore_saved_gate_run() {
        let named = GatedFile::ALL
            .into_iter()
            .find(|file| std::env::var(file.variable("KLD_REPORT")).is_ok())
            .expect("set an OCELOTL_*_KLD_REPORT");
        let read = |name: &str| {
            let path = named.path(name);
            fs::read_to_string(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
        };
        let report: serde_json::Value =
            serde_json::from_str(&read("KLD_REPORT")).expect("report must parse");
        let file = GatedFile::ALL
            .into_iter()
            .find(|q| report["model"] == q.artifact())
            .expect("the report names a pinned upload");
        let mut scores = Vec::new();
        let mut flip_leads = Vec::new();
        for line in read("KLD_POSITIONS").lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            assert_eq!(f.len(), 7, "{line}");
            let same_top = f[3] == f[5];
            if !same_top {
                flip_leads.push(f[4].parse::<f64>().expect("cpu_lead_nats"));
            }
            scores.push(kld::TokenScore {
                kld: f[6].parse().expect("kld"),
                same_top,
                nll: 0.0,
                nll_base: 0.0,
            });
        }
        let s = kld::summarize(&scores);
        let floor = load_gate_fixture("noise_floor", file);
        assert_eq!(s.count as u64, floor["scored_tokens"].as_u64().unwrap());
        assert_eq!(report["ocelotl_disagreements"], flip_leads.len());
        for (metric, value) in [
            ("mean_kld", s.mean_kld),
            ("p99_kld", s.p99_kld),
            ("max_kld", s.max_kld),
            ("top1_agreement_pct", 100.0 * s.same_top),
        ] {
            let saved = report[metric].as_f64().expect("report metric");
            assert!(
                (value - saved).abs() <= 1.0e-12 * saved.abs(),
                "{metric}: {value} from the CSV, {saved} in the report"
            );
        }
        let verdict = judge_gate(file, &s, &flip_leads);
        eprintln!(
            "re-scored {}: mean {:.6} p99 {:.6} max {:.6} top-1 {:.3}%, {} disagreements, allowed {:.1} (CUDA {}); confident {}; failures {:?}",
            file.artifact(),
            s.mean_kld,
            s.p99_kld,
            s.max_kld,
            100.0 * s.same_top,
            flip_leads.len(),
            verdict.allowed_disagreements,
            verdict.cuda_disagreements,
            serde_json::json!(verdict.confident_rows),
            verdict.failures
        );
        assert!(
            verdict.failures.is_empty(),
            "outside the llama.cpp noise floor: {:?}",
            verdict.failures
        );
    }
}
