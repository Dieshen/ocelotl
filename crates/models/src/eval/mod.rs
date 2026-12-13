//! Evaluation shared by the models: scoring a transcript against a reference
//! does not depend on which model produced it.
//!
//! `whisper::wer` re-exports [`wer`], so code that imported it from there keeps
//! working.

pub mod wer;

pub use wer::{
    WerCorpusCase, WerCorpusCaseScore, WerCorpusReport, WerEditCounts, WerScore,
    normalize_transcript, score_wer_corpus, wer_edit_counts, wer_score,
};

#[cfg(test)]
mod tests {
    /// The old import paths still name the same items: dropping the
    /// re-exports in `whisper` breaks this at compile time.
    #[test]
    fn whisper_still_re_exports_word_error_rate() {
        let via_eval = super::wer_score("a b c", "a x c").unwrap();
        let via_module = crate::whisper::wer::wer_score("a b c", "a x c").unwrap();
        let via_flat = crate::whisper::wer_score("a b c", "a x c").unwrap();
        assert_eq!(via_eval, via_module);
        assert_eq!(via_eval, via_flat);
        assert_eq!(via_eval.counts.substitutions, 1);
    }
}
