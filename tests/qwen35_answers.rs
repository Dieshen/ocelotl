//! Qwen3.5 from a question to an answer: chat template, tokens, model, text.

use std::path::PathBuf;
use std::sync::Arc;

use ocelotl::load_gguf_tokenizer;
use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};
use ocelotl_models::qwen::Qwen35Model;
use ocelotl_tokenizer::{ChatMessage, ChatTemplate, Tokenizer};

fn local_path() -> PathBuf {
    PathBuf::from(std::env::var("OCELOTL_QWEN35_GGUF_PATH").expect("the model's path"))
}

fn model() -> Qwen35Model {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let kernels = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads);
    Qwen35Model::load(&local_path(), Arc::new(kernels.unwrap())).unwrap()
}

/// Ask a question, take the most likely token each time, and expect the answer. `next`
/// reads some tokens and gives the one that should follow them.
fn expect_paris(mut next: impl FnMut(&[TokenId]) -> TokenId) {
    let path = local_path();
    let metadata = ocelotl_loader::inspect_gguf_tokenizer(&path).unwrap();
    let template = ChatTemplate::from_jinja(&metadata.chat_template.unwrap()).unwrap();
    let end = metadata.eos_token_id.expect("an end-of-text token");
    let tokenizer = load_gguf_tokenizer(&path).unwrap();

    let question = ChatMessage {
        role: "user".to_string(),
        content: "What is the capital of France? Answer in one sentence.".to_string(),
    };
    let prompt = template.apply(&[question], true).unwrap();
    let mut token = next(&tokenizer.encode_with_configured_bos(&prompt).unwrap());
    let mut answer: Vec<TokenId> = Vec::new();
    while token.0 != end && answer.len() < MOST {
        answer.push(token);
        token = next(&[token]);
    }
    let text = tokenizer.decode(&answer).unwrap();
    println!("{text}");
    assert!(
        token.0 == end,
        "no end after {} tokens: {text}",
        answer.len()
    );
    assert!(text.contains("Paris"), "{text}");
}

/// Tokens an answer in one sentence may take.
const MOST: usize = 40;

/// Through the state, one token a call.
#[test]
#[ignore = "requires OCELOTL_QWEN35_GGUF_PATH, a qwen35 or qwen35moe GGUF"]
fn local_qwen35_answers_a_question() {
    let model = model();
    let mut state = model.new_state();
    expect_paris(|tokens| {
        let logits = model.extend(&mut state, tokens, tokens.len() - 1).unwrap();
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        TokenId(best.unwrap() as u32)
    });
}

/// On the GPU, replayed where it can be. With `OCELOTL_QWEN35_HOST_LAYERS` the experts of
/// as many layers stay on the host.
#[cfg(any(
    feature = "cubecl-wgpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip"
))]
#[test]
#[ignore = "requires a GPU and OCELOTL_QWEN35_GGUF_PATH, a qwen35 or qwen35moe GGUF"]
fn local_qwen35_answers_a_question_on_the_gpu() {
    use ocelotl_kernels::CubeClKernelBackend;
    use ocelotl_models::qwen::Qwen35DeviceModel;

    let host_layers = std::env::var("OCELOTL_QWEN35_HOST_LAYERS");
    let host_layers = host_layers.map_or(0, |n| n.parse().expect("a number of layers"));
    let backend = CubeClKernelBackend::new_gpu(0);
    let model = Qwen35DeviceModel::place_part(model(), backend, host_layers).unwrap();
    let mut state = model.new_state(256).unwrap().record_steps();
    expect_paris(|tokens| model.extend_top(&mut state, tokens).unwrap().0);
    println!("{:?}", state.replays_steps());
}
