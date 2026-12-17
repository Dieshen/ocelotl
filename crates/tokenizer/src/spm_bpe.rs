//! SentencePiece-style BPE over raw UTF-8, as llama.cpp tokenizes models whose
//! GGUF says `tokenizer.ggml.model = "gemma4"` (`LLAMA_VOCAB_PRE_TYPE_GEMMA4`
//! in `src/llama-vocab.cpp` at the pinned llama.cpp tag):
//!
//! 1. Split the text on special tokens, longest first; each match is its id.
//! 2. In the remaining raw fragments, replace every space with U+2581 (`▁`).
//! 3. Split each fragment into runs of newlines and runs of everything else.
//!    There is no split at word boundaries.
//! 4. A newline-only run that is itself a token is that token.
//! 5. Otherwise BPE starts from the run's UTF-8 characters and repeatedly
//!    merges the adjacent pair with the lowest merge rank, leftmost first.
//! 6. A final piece that is not a token becomes one `<0xXX>` token per byte;
//!    a byte with no such token is dropped, as llama.cpp drops it.
//!
//! No GPT-2 byte-to-unicode mapping is involved: token strings are raw UTF-8.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub(crate) const ESCAPED_SPACE: &str = "\u{2581}";

pub(crate) struct SpmBpe {
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
    ranks: HashMap<(String, String), u32>,
    byte_ids: [Option<u32>; 256],
    /// Special tokens matched in text, longest first.
    specials: Vec<(String, u32)>,
    /// Ids skipped when decoding (control and unknown tokens).
    skip_on_decode: Vec<bool>,
}

impl SpmBpe {
    /// `merges` are `(left, right)` in rank order. `specials` are the tokens
    /// matched literally in text; `skip_on_decode` marks ids left out of
    /// decoded text.
    pub(crate) fn new(
        tokens: &[String],
        merges: &[(String, String)],
        specials: Vec<(String, u32)>,
        skip_on_decode: Vec<bool>,
    ) -> Self {
        let token_to_id = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let ranks = merges
            .iter()
            .enumerate()
            .map(|(i, (l, r))| ((l.clone(), r.clone()), i as u32))
            .collect();
        let mut byte_ids = [None; 256];
        for (byte, slot) in byte_ids.iter_mut().enumerate() {
            *slot = tokens
                .iter()
                .position(|t| *t == format!("<0x{byte:02X}>"))
                .map(|i| i as u32);
        }
        // An empty special token would match everywhere and never advance:
        // a GGUF that carries one gets it ignored, not an endless loop.
        let mut specials: Vec<(String, u32)> = specials
            .into_iter()
            .filter(|(text, _)| !text.is_empty())
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Self {
            token_to_id,
            id_to_token: tokens.to_vec(),
            ranks,
            byte_ids,
            specials,
            skip_on_decode,
        }
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for fragment in self.partition_specials(text) {
            match fragment {
                Fragment::Special(id) => out.push(id),
                Fragment::Raw(raw) => {
                    let escaped = raw.replace(' ', ESCAPED_SPACE);
                    for run in newline_runs(&escaped) {
                        self.encode_run(run, &mut out);
                    }
                }
            }
        }
        out
    }

    pub(crate) fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let index = id as usize;
            if self.skip_on_decode.get(index).copied().unwrap_or(false) {
                continue;
            }
            let Some(token) = self.id_to_token.get(index) else {
                continue;
            };
            match byte_token_value(token) {
                Some(byte) => bytes.push(byte),
                None => bytes.extend_from_slice(token.as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).replace(ESCAPED_SPACE, " ")
    }

    /// Split on special tokens, longest first: each special splits every raw
    /// fragment left so far at each of its occurrences, as llama.cpp's
    /// `tokenizer_st_partition` does.
    fn partition_specials<'a>(&self, text: &'a str) -> Vec<Fragment<'a>> {
        let mut fragments = vec![Fragment::Raw(text)];
        for (special, id) in &self.specials {
            let mut next = Vec::with_capacity(fragments.len());
            for fragment in fragments {
                let Fragment::Raw(raw) = fragment else {
                    next.push(fragment);
                    continue;
                };
                let mut rest = raw;
                while let Some(at) = rest.find(special.as_str()) {
                    if at > 0 {
                        next.push(Fragment::Raw(&rest[..at]));
                    }
                    next.push(Fragment::Special(*id));
                    rest = &rest[at + special.len()..];
                }
                if !rest.is_empty() {
                    next.push(Fragment::Raw(rest));
                }
            }
            fragments = next;
        }
        fragments
    }

    fn encode_run(&self, run: &str, out: &mut Vec<u32>) {
        if run.bytes().all(|b| b == b'\n') {
            if let Some(&id) = self.token_to_id.get(run) {
                out.push(id);
                return;
            }
        }
        for piece in self.bpe(run) {
            match self.token_to_id.get(piece) {
                Some(&id) => out.push(id),
                None => out.extend(piece.bytes().filter_map(|b| self.byte_ids[b as usize])),
            }
        }
    }

    /// BPE from characters: always merge the adjacent pair with the lowest
    /// rank, leftmost on ties. A heap holds candidate pairs; an entry whose
    /// symbols changed since it was pushed is skipped when popped.
    fn bpe<'a>(&self, word: &'a str) -> Vec<&'a str> {
        // Symbols as byte ranges, linked left to right.
        let start: Vec<usize> = word.char_indices().map(|(i, _)| i).collect();
        let n = start.len();
        if n == 0 {
            return Vec::new();
        }
        let mut end: Vec<usize> = start[1..].to_vec();
        end.push(word.len());
        let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
        let mut next: Vec<Option<usize>> = (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
        let mut alive = vec![true; n];

        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>,
                    left: usize,
                    right: usize,
                    start: &[usize],
                    end: &[usize]| {
            let pair = (
                word[start[left]..end[left]].to_string(),
                word[start[right]..end[right]].to_string(),
            );
            if let Some(&rank) = self.ranks.get(&pair) {
                heap.push(Reverse((rank, left, right, end[left], end[right])));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, i, i + 1, &start, &end);
        }
        while let Some(Reverse((_, left, right, left_end, right_end))) = heap.pop() {
            // Stale if either symbol was merged away or has grown since.
            if !alive[left]
                || !alive[right]
                || next[left] != Some(right)
                || end[left] != left_end
                || end[right] != right_end
            {
                continue;
            }
            end[left] = end[right];
            alive[right] = false;
            next[left] = next[right];
            if let Some(after) = next[right] {
                prev[after] = Some(left);
            }
            if let Some(before) = prev[left] {
                push(&mut heap, before, left, &start, &end);
            }
            if let Some(after) = next[left] {
                push(&mut heap, left, after, &start, &end);
            }
        }
        (0..n)
            .filter(|&i| alive[i])
            .map(|i| &word[start[i]..end[i]])
            .collect()
    }
}

enum Fragment<'a> {
    Raw(&'a str),
    Special(u32),
}

/// Runs of `\n` and runs of anything else, in order (llama.cpp's
/// `[^\n]+|[\n]+`).
fn newline_runs(text: &str) -> Vec<&str> {
    let mut runs = Vec::new();
    let mut run_start = 0;
    let bytes = text.as_bytes();
    for i in 1..=bytes.len() {
        if i == bytes.len() || (bytes[i] == b'\n') != (bytes[i - 1] == b'\n') {
            runs.push(&text[run_start..i]);
            run_start = i;
        }
    }
    runs
}

fn byte_token_value(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2).then(|| u8::from_str_radix(hex, 16).ok())?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(list: &[&str]) -> Vec<String> {
        list.iter().map(|t| t.to_string()).collect()
    }

    fn merges(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter()
            .map(|(l, r)| (l.to_string(), r.to_string()))
            .collect()
    }

    fn tiny() -> SpmBpe {
        // ids: 0 <bos>, 1 <0x41>, 2 <0xC3>, 3 <0xA9>, 4 \n, 5 \n\n, 6 a, 7 b,
        // 8 ▁, 9 ab, 10 ▁ab, 11 ba, 12 <|t>, 13 c, 14 aa
        let t = tokens(&[
            "<bos>",
            "<0x41>",
            "<0xC3>",
            "<0xA9>",
            "\n",
            "\n\n",
            "a",
            "b",
            "\u{2581}",
            "ab",
            "\u{2581}ab",
            "ba",
            "<|t>",
            "c",
            "aa",
        ]);
        let m = merges(&[("a", "b"), ("\u{2581}", "ab"), ("b", "a"), ("a", "a")]);
        let mut skip = vec![false; t.len()];
        skip[0] = true;
        SpmBpe::new(&t, &m, vec![("<bos>".into(), 0), ("<|t>".into(), 12)], skip)
    }

    #[test]
    fn spaces_become_the_escaped_space_and_merge_with_the_word() {
        assert_eq!(tiny().encode(" ab"), vec![10]);
        assert_eq!(tiny().encode("ab ab"), vec![9, 10]);
    }

    #[test]
    fn lowest_rank_wins_and_ties_go_left() {
        // "bab": pairs (b,a) rank 2 and (a,b) rank 0 -> "b" + "ab".
        assert_eq!(tiny().encode("bab"), vec![7, 9]);
        // "aaa": (a,a) at 0 and at 1 share a rank and overlap, so the order
        // shows: leftmost first gives aa + a, rightmost first a + aa.
        assert_eq!(tiny().encode("aaa"), vec![14, 6]);
    }

    #[test]
    fn newline_runs_are_whole_tokens_and_split_the_text() {
        assert_eq!(tiny().encode("a\n\nb"), vec![6, 5, 7]);
        assert_eq!(tiny().encode("\n"), vec![4]);
        // No "\n\n\n" token: the run goes through BPE (no merges) per char.
        assert_eq!(tiny().encode("\n\n\n"), vec![4, 4, 4]);
    }

    #[test]
    fn unknown_pieces_fall_back_to_byte_tokens_or_are_dropped() {
        // 'A' is <0x41>; 'é' is C3 A9; 'Z' (0x5A) has no byte token: dropped.
        assert_eq!(tiny().encode("A"), vec![1]);
        assert_eq!(tiny().encode("\u{e9}"), vec![2, 3]);
        assert_eq!(tiny().encode("Z"), Vec::<u32>::new());
    }

    #[test]
    fn special_tokens_split_the_text_before_escaping() {
        assert_eq!(tiny().encode("<|t> ab<bos>c"), vec![12, 10, 0, 13]);
    }

    #[test]
    fn an_empty_special_token_is_ignored_not_looped_on() {
        let t = tokens(&["", "a", "b"]);
        let spm = SpmBpe::new(&t, &[], vec![(String::new(), 0)], vec![true, false, false]);
        assert_eq!(spm.encode("ab"), vec![1, 2]);
    }

    #[test]
    fn decode_restores_spaces_and_bytes_and_skips_control_tokens() {
        let spm = tiny();
        assert_eq!(spm.decode(&[0, 9, 10, 2, 3]), "ab ab\u{e9}");
    }
}
