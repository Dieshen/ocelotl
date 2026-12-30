//! Qwen3.5's own chat template, read from its GGUF, against Python's Jinja2
//! (`tools/chat-template-fixture.py`).

use ocelotl_core::OcelotlError;
use ocelotl_tokenizer::{ChatTemplate, ChatTemplateOptions};
use serde::Deserialize;
use serde_json::Value;

/// Messages and tools keep the order of their keys: `serde_json` with `preserve_order`.
#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<Value>,
    tools: Vec<Value>,
    add_generation_prompt: bool,
    enable_thinking: bool,
    rendered: Option<String>,
    refused: Option<String>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[test]
#[ignore = "requires OCELOTL_QWEN35_GGUF_PATH, unsloth's Qwen3.5-2B-Q4_K_M.gguf"]
fn local_qwen35_template_renders_as_in_python() {
    let path = std::env::var("OCELOTL_QWEN35_GGUF_PATH").expect("OCELOTL_QWEN35_GGUF_PATH");
    let source = ocelotl_loader::inspect_gguf_tokenizer(path.as_ref())
        .unwrap()
        .chat_template;
    let template = ChatTemplate::from_jinja(&source.expect("a chat template")).unwrap();
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/chat/qwen35_2b.json"
    );
    let fixture: Fixture = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    assert_eq!(fixture.cases.len(), 16);
    for case in fixture.cases {
        let options = ChatTemplateOptions {
            add_generation_prompt: case.add_generation_prompt,
            enable_thinking: case.enable_thinking,
            bos_token: None,
        };
        let got = template.apply_with_options(&case.messages, &case.tools, &options);
        match (got, case.rendered, case.refused) {
            (Ok(got), Some(want), None) => assert_eq!(got, want, "{}", case.name),
            (Err(OcelotlError::InvalidRequest(e)), None, Some(why)) => {
                assert_eq!(e.message, why, "{}", case.name);
            }
            (got, want, why) => panic!("{}: {got:?}, not {want:?} or {why:?}", case.name),
        }
    }
}
