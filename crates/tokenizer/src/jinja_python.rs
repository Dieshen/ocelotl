//! What chat templates take from Python, and MiniJinja does not have: methods of strings,
//! `raise_exception`, and the spelling of values. The reference is Hugging Face's
//! `transformers`, whose templates run in Python's Jinja2.

use std::fmt;

use minijinja::value::{Kwargs, Value, ValueKind, from_args};
use minijinja::{Environment, Error, ErrorKind, State};

/// A template's own refusal of what it was given, by `raise_exception`.
#[derive(Debug)]
pub(crate) struct Refusal(pub(crate) String);

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refusal {}

impl Refusal {
    /// The refusal behind an error, however many macros and blocks are around it.
    pub(crate) fn behind(error: &Error) -> Option<&Self> {
        let mut next: Option<&(dyn std::error::Error + 'static)> = Some(error);
        while let Some(error) = next {
            if let Some(refusal) = error.downcast_ref() {
                return Some(refusal);
            }
            next = error.source();
        }
        None
    }
}

pub(crate) fn install(env: &mut Environment<'static>) {
    env.add_function(
        "raise_exception",
        |message: String| -> Result<Value, Error> {
            let error = Error::new(ErrorKind::InvalidOperation, message.clone());
            Err(error.with_source(Refusal(message)))
        },
    );
    env.add_filter("tojson", to_json);
    env.add_filter("string", |value: Value| spelled(&value));
    env.set_unknown_method_callback(method);
}

/// `str(value)` for what a tool's argument can be on its own.
fn spelled(value: &Value) -> String {
    match value.kind() {
        ValueKind::Bool if value.is_true() => "True".to_string(),
        ValueKind::Bool => "False".to_string(),
        ValueKind::None => "None".to_string(),
        _ => value.to_string(),
    }
}

fn method(_: &State, value: &Value, name: &str, args: &[Value]) -> Result<Value, Error> {
    let Some(text) = value.as_str() else {
        return Err(Error::from(ErrorKind::UnknownMethod));
    };
    let trimmed = |start: bool, end: bool| {
        let (chars,): (Option<&str>,) = from_args(args)?;
        let drop = |c: char| chars.map_or(c.is_whitespace(), |chars| chars.contains(c));
        let text = if start {
            text.trim_start_matches(drop)
        } else {
            text
        };
        let text = if end {
            text.trim_end_matches(drop)
        } else {
            text
        };
        Ok(Value::from(text))
    };
    match name {
        "startswith" => {
            let (prefix,): (&str,) = from_args(args)?;
            Ok(Value::from(text.starts_with(prefix)))
        }
        "endswith" => {
            let (suffix,): (&str,) = from_args(args)?;
            Ok(Value::from(text.ends_with(suffix)))
        }
        "strip" => trimmed(true, true),
        "lstrip" => trimmed(true, false),
        "rstrip" => trimmed(false, true),
        "split" => {
            let (separator,): (Option<&str>,) = from_args(args)?;
            match separator {
                Some("") => {
                    let message = "split: empty separator";
                    Err(Error::new(ErrorKind::InvalidOperation, message))
                }
                Some(separator) => Ok(text.split(separator).map(Value::from).collect()),
                None => Ok(text.split_whitespace().map(Value::from).collect()),
            }
        }
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

/// `json.dumps(value, ensure_ascii=False)`: a space after `,` and `:`, keys in their own
/// order, and nothing escaped for HTML. An argument such as `indent` is refused, because
/// leaving it out unsaid would change the prompt.
fn to_json(value: Value, options: Kwargs) -> Result<Value, Error> {
    options.assert_all_used()?;
    let mut out = String::new();
    write_json(&value, &mut out)?;
    Ok(Value::from_safe_string(out))
}

fn write_json(value: &Value, out: &mut String) -> Result<(), Error> {
    match value.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool | ValueKind::Number => out.push_str(&value.to_string()),
        ValueKind::String => write_json_string(value.as_str().unwrap_or_default(), out),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, item) in value.try_iter()?.enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                write_json(&item, out)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for (i, key) in value.try_iter()?.enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                write_json_string(&key.to_string(), out);
                out.push_str(": ");
                write_json(&value.get_item(&key)?, out)?;
            }
            out.push('}');
        }
        kind => {
            let message = format!("tojson: {kind} has no JSON");
            return Err(Error::new(ErrorKind::BadSerialization, message));
        }
    }
    Ok(())
}

fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(source: &str) -> Result<String, Error> {
        let mut env = Environment::new();
        install(&mut env);
        env.render_str(source, minijinja::context! {})
    }

    #[test]
    fn strings_have_pythons_methods() {
        for (source, want) in [
            (
                r"{{ 'abc'.startswith('ab') }} {{ 'abc'.startswith('b') }}",
                "true false",
            ),
            (
                r"{{ 'abc'.endswith('bc') }} {{ 'abc'.endswith('b') }}",
                "true false",
            ),
            (r"[{{ '\n\n a\n'.lstrip('\n') }}]", "[ a\n]"),
            (r"[{{ '\n a\n\n'.rstrip('\n') }}]", "[\n a]"),
            (r"[{{ ' \n a '.strip() }}]", "[a]"),
            (r"{{ 'a</t>b</t>c'.split('</t>')[-1] }}", "c"),
            (r"{{ 'abc'.split('x')[0] }}", "abc"),
            (r"{{ ' a  b '.split() | length }}", "2"),
        ] {
            assert_eq!(render(source).unwrap(), want, "{source}");
        }
        assert!(render("{{ 'a'.split('') }}").is_err());
        assert!(render("{{ 'a'.casefold() }}").is_err());
        assert!(render("{{ [3].startswith('a') }}").is_err());
    }

    /// Without MiniJinja's feature for it, `loop.previtem` is undefined, thus false: a
    /// template would leave something out and say nothing.
    #[test]
    fn a_loop_knows_the_items_beside_it() {
        let source = "{% for x in 'abc' %}{{ loop.previtem }}{{ loop.nextitem }} {% endfor %}";
        assert_eq!(render(source).unwrap(), "b ac b ");
    }

    #[test]
    fn values_are_spelled_as_python_does() {
        let source = "{{ true|string }} {{ false|string }} {{ none|string }} {{ 2|string }}";
        assert_eq!(render(source).unwrap(), "True False None 2");
    }

    #[test]
    fn json_is_written_as_pythons_dumps() {
        let value = minijinja::context! {
            x => Value::from_iter([
                ("z", Value::from_serialize((1, 2.5, true, None::<i32>))),
                ("a", Value::from_iter(Vec::<(String, Value)>::new())),
                ("ä", Value::from("<\"\\\n\u{1}'")),
            ]),
        };
        let mut env = Environment::new();
        install(&mut env);
        let got = env.render_str("{{ x | tojson }}", value).unwrap();
        let want = r#"{"z": [1, 2.5, true, null], "a": {}, "ä": "<\"\\\n\u0001'"}"#;
        assert_eq!(got, want);
        assert!(render("{{ [1] | tojson(indent=2) }}").is_err());
    }
}
