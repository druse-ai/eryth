//! How many tokens a text has at least, counted without tokenizing it: that takes over 100 times the text's size in
//! memory, so a text that cannot fit the context is refused first (docs/server.md).

use tokenizers::models::ModelWrapper;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::{SplitDelimiterBehavior, Tokenizer};

/// 1.0 in the weights below
const ONE: u64 = 1 << 32;

/// Per byte, 1 / the length of the longest token that contains it. A token's bytes then add up to 1 at most, however
/// the text is split into tokens, so the sum over a text is never more than its number of tokens.
pub struct MinTokens([u64; 256]);

/// The byte that a character of a ByteLevel vocabulary stands for (GPT-2's bytes_to_unicode, inverted).
pub fn byte_level() -> [Option<u8>; 512] {
    let mut inverse = [None; 512];
    let mut extra = 256;
    for b in 0u8..=255 {
        let cp = match b {
            33..=126 | 161..=172 | 174..=255 => b as usize,
            _ => {
                extra += 1;
                extra - 1
            }
        };
        inverse[cp] = Some(b);
    }
    inverse
}

/// Whether every byte of a text ends up in a token: nothing on the way changes, drops or cuts off text.
fn keeps_all(t: &Tokenizer) -> bool {
    let keeps = |p: &PreTokenizerWrapper| match p {
        PreTokenizerWrapper::Split(s) => s.behavior != SplitDelimiterBehavior::Removed,
        PreTokenizerWrapper::ByteLevel(_) => true,
        _ => false,
    };
    let split = match t.get_pre_tokenizer() {
        Some(PreTokenizerWrapper::Sequence(s)) => {
            let s = s.as_ref();
            s.iter().all(keeps) && matches!(s.last(), Some(PreTokenizerWrapper::ByteLevel(_)))
        }
        Some(PreTokenizerWrapper::ByteLevel(_)) => true,
        _ => false,
    };
    let marked = |s: &Option<String>| s.as_ref().is_some_and(|s| !s.is_empty());
    let plain = matches!(t.get_model(), ModelWrapper::BPE(m)
        if m.unk_token.is_none() && !marked(&m.continuing_subword_prefix) && !marked(&m.end_of_word_suffix));
    let strips = t.get_added_tokens_decoder().values().any(|a| a.lstrip || a.rstrip);
    split && plain && !strips && t.get_normalizer().is_none() && t.get_truncation().is_none()
}

impl MinTokens {
    /// For a tokenizer of another kind than the ones eryth's models have, every text counts as 0 tokens.
    pub fn new(t: &Tokenizer) -> MinTokens {
        let mut longest = [0u64; 256];
        if !keeps_all(t) {
            return MinTokens(longest);
        }
        let mut add = |token: &[u8]| {
            for b in token {
                longest[*b as usize] = longest[*b as usize].max(token.len() as u64);
            }
        };
        let of = byte_level();
        let mut alone = [false; 256];
        for piece in t.get_vocab(false).keys() {
            let raw: Option<Vec<u8>> = piece.chars().map(|c| of.get(c as usize).copied().flatten()).collect();
            // a piece with other characters never comes out of ByteLevel text
            let Some(raw) = raw else { continue };
            if let [b] = raw[..] {
                alone[b as usize] = true;
            }
            add(&raw);
        }
        t.get_added_tokens_decoder().values().for_each(|a| add(a.content.as_bytes()));
        // rounded down; a byte that is no token by itself can be dropped
        MinTokens(std::array::from_fn(|b| if alone[b] { ONE / longest[b] } else { 0 }))
    }

    pub fn of(&self, text: &str) -> usize {
        (text.bytes().map(|b| self.0[b as usize]).sum::<u64>() / ONE) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    /// A ByteLevel BPE tokenizer with these merges besides all single bytes, and one special token.
    fn tokenizer(merges: &[(&str, &str)], change: impl Fn(&mut Value)) -> Tokenizer {
        let of = byte_level();
        let mut vocab: Vec<String> = (0..512).filter(|c| of[*c].is_some()).map(|c| char::from_u32(c as u32).unwrap().into()).collect();
        vocab.extend(merges.iter().map(|(a, b)| format!("{a}{b}")));
        let vocab: serde_json::Map<String, Value> = vocab.into_iter().enumerate().map(|(i, s)| (s, json!(i))).collect();
        let special = json!({"id": vocab.len(), "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true});
        let mut t = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [special], "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s+|\\S+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}]},
            "post_processor": null, "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
                "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab,
                "merges": merges.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>()}});
        change(&mut t);
        Tokenizer::from_bytes(t.to_string()).unwrap()
    }

    const MERGES: [(&str, &str); 6] = [("a", "b"), ("ab", "ab"), ("Ġ", "Ġ"), ("ĠĠ", "ĠĠ"), ("Ã", "©"), ("c", "Ã©")];

    #[test]
    fn never_more_than_the_tokens() {
        let t = tokenizer(&MERGES, |_| {});
        let m = MinTokens::new(&t);
        assert_eq!(m.of(&"abab".repeat(1000)), 1000, "exact where all tokens are the longest");
        assert_eq!(m.of(&" ".repeat(4000)), 1000);
        assert_eq!(m.of("xyz"), 3);
        assert_eq!(m.of(&"<|end|>".repeat(100)), 99, "rounded down");
        let mut n = 1u64;
        let parts = ["a", "b", "ab", " ", "  ", "é", "cé", "ñ", "<|end|>", "<|", "日", "\u{301}", "\n", "x"];
        for _ in 0..500 {
            let text: String = (0..40)
                .map(|_| {
                    n = n.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    parts[(n >> 33) as usize % parts.len()]
                })
                .collect();
            let tokens = t.encode(text.as_str(), false).unwrap().len();
            assert!(m.of(&text) <= tokens, "{text:?}: {} > {tokens}", m.of(&text));
        }
    }

    #[test]
    fn a_tokenizer_that_can_lose_text_counts_nothing() {
        let changes: [&dyn Fn(&mut Value); 6] = [
            &|t| t["normalizer"] = json!({"type": "NFC"}),
            &|t| t["pre_tokenizer"] = json!({"type": "Whitespace"}),
            &|t| t["pre_tokenizer"]["pretokenizers"][0]["behavior"] = json!("Removed"),
            &|t| t["added_tokens"][0]["rstrip"] = json!(true),
            &|t| t["model"]["unk_token"] = json!("a"),
            &|t| t["truncation"] = json!({"direction": "Right", "max_length": 5, "strategy": "LongestFirst", "stride": 0}),
        ];
        for (i, c) in changes.iter().enumerate() {
            assert_eq!(MinTokens::new(&tokenizer(&MERGES, c)).of(&"abab".repeat(1000)), 0, "{i}");
        }
        // a byte without a token of its own is left out by BPE
        let t = tokenizer(&MERGES, |t| {
            t["model"]["vocab"].as_object_mut().unwrap().shift_remove("x");
        });
        assert_eq!(MinTokens::new(&t).of("xxxxz"), 1);
    }
}
