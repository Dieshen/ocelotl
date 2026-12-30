//! Qwen3.5 from a question to an answer: chat template, tokens, model, text.

use std::path::PathBuf;
use std::sync::Arc;

use ocelotl::load_gguf_tokenizer;
use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};
use ocelotl_models::qwen::Qwen35Model;
use ocelotl_tokenizer::{ChatMessage, ChatTemplate, Tokenizer};

/// The most likely token each time, through the state, one token a call.
#[test]
#[ignore = "requires OCELOTL_QWEN35_GGUF_PATH, unsloth's Qwen3.5-2B-Q4_K_M.gguf"]
fn local_qwen35_answers_a_question() {
    let path = PathBuf::from(std::env::var("OCELOTL_QWEN35_GGUF_PATH").expect("the model's path"));
    let metadata = ocelotl_loader::inspect_gguf_tokenizer(&path).unwrap();
    let template = ChatTemplate::from_jinja(&metadata.chat_template.unwrap()).unwrap();
    let end = metadata.eos_token_id.expect("an end-of-text token");
    let tokenizer = load_gguf_tokenizer(&path).unwrap();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let kernels = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads);
    let model = Qwen35Model::load(&path, Arc::new(kernels.unwrap())).unwrap();

    let question = ChatMessage {
        role: "user".to_string(),
        content: "What is the capital of France? Answer in one sentence.".to_string(),
    };
    let prompt = template.apply(&[question], true).unwrap();
    let mut next = tokenizer.encode_with_configured_bos(&prompt).unwrap();
    let mut state = model.new_state();
    let mut answer: Vec<TokenId> = Vec::new();
    let ended = loop {
        let logits = model.extend(&mut state, &next, next.len() - 1).unwrap();
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        let token = TokenId(best.unwrap() as u32);
        if token.0 == end {
            break true;
        }
        answer.push(token);
        if answer.len() == 40 {
            break false;
        }
        next = vec![token];
    };
    let text = tokenizer.decode(&answer).unwrap();
    println!("{text}");
    assert!(ended, "no end after {} tokens: {text}", answer.len());
    assert!(text.contains("Paris"), "{text}");
}
