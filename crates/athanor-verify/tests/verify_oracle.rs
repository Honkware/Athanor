use athanor_verify::VerifyError;
use athanor_verify::automaton::{
    JsonSchemaAutomaton, JsonSchemaOptions, LockstepAutomaton, MaskResult, RegexGbnfAutomaton,
    StateId, TokTrie, TokenBitmask, TrieNode,
};
use athanor_verify::bench_guard::{
    BenchGuard, BenchRepInput, BenchSample, CacheProbe, DecodeBenchConfig, WARMUP_REPS,
    WorkloadDigest, greedy_pick,
};
use athanor_verify::kernel_check::{CellOutcome, CellRunConfig, CellSpec, CellTracker};
use athanor_verify::parity::{
    CalibrationBand, GeometryManifest, KL_NOISE, KL_WRONG, KvQualityGate, LayerTap, MarginClause,
    Verdict, compare_activation_dirs, compare_hidden_states, compare_logits, cosine_similarity,
    kl_divergence, rel_l2, softmax_f64, total_variation, ulps_between,
};
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

// Independent naive recursive-descent JSON + Schema prefix validator (oracle).
struct NaivePrefixValidator<'a> {
    bytes: &'a [u8],
    pos: usize,
    allow_ws: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixState {
    Complete,
    Incomplete,
}

impl<'a> NaivePrefixValidator<'a> {
    fn check_prefix(bytes: &[u8], schema: &Value, allow_ws: bool) -> Result<PrefixState, ()> {
        let mut p = NaivePrefixValidator {
            bytes,
            pos: 0,
            allow_ws,
        };
        let state = p.parse_value(schema)?;
        if state == PrefixState::Incomplete {
            return Ok(PrefixState::Incomplete);
        }
        while p.pos < p.bytes.len() {
            if p.allow_ws && matches!(p.bytes[p.pos], b' ' | b'\t' | b'\n' | b'\r') {
                p.pos += 1;
            } else {
                return Err(());
            }
        }
        Ok(PrefixState::Complete)
    }

    fn skip_ws(&mut self) -> bool {
        while self.pos < self.bytes.len() {
            if self.allow_ws && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                return false;
            }
        }
        true
    }

    fn parse_value(&mut self, schema: &Value) -> Result<PrefixState, ()> {
        if self.skip_ws() {
            return Ok(PrefixState::Incomplete);
        }
        if let Some(enum_arr) = schema.get("enum").and_then(Value::as_array) {
            return self.parse_enum(enum_arr);
        }
        if let Some(union_arr) = schema.get("anyOf").and_then(Value::as_array) {
            let saved = self.pos;
            for variant in union_arr {
                self.pos = saved;
                if let Ok(st) = self.parse_value(variant) {
                    return Ok(st);
                }
            }
            return Err(());
        }
        let ty = schema.get("type").and_then(Value::as_str).unwrap_or("any");
        match ty {
            "null" => self.parse_literal(b"null"),
            "boolean" => {
                if self.bytes[self.pos] == b't' {
                    self.parse_literal(b"true")
                } else if self.bytes[self.pos] == b'f' {
                    self.parse_literal(b"false")
                } else {
                    Err(())
                }
            }
            "string" => self.parse_string().map(|st| st.0),
            "integer" => self.parse_number(true),
            "number" => self.parse_number(false),
            "array" => self.parse_array(schema),
            "object" => self.parse_object(schema),
            "any" => match self.bytes[self.pos] {
                b'n' => self.parse_literal(b"null"),
                b't' => self.parse_literal(b"true"),
                b'f' => self.parse_literal(b"false"),
                b'"' => self.parse_string().map(|st| st.0),
                b'-' | b'0'..=b'9' => self.parse_number(false),
                b'[' => self.parse_array(&Value::Object(Default::default())),
                b'{' => self.parse_object(&Value::Object(Default::default())),
                _ => Err(()),
            },
            _ => Err(()),
        }
    }

    fn parse_literal(&mut self, lit: &[u8]) -> Result<PrefixState, ()> {
        for &expected in lit {
            if self.pos >= self.bytes.len() {
                return Ok(PrefixState::Incomplete);
            }
            if self.bytes[self.pos] != expected {
                return Err(());
            }
            self.pos += 1;
        }
        Ok(PrefixState::Complete)
    }

    fn parse_enum(&mut self, arr: &[Value]) -> Result<PrefixState, ()> {
        let mut cands: Vec<Vec<u8>> = arr
            .iter()
            .map(|v| serde_json::to_vec(v).unwrap())
            .collect();
        cands.sort();
        cands.dedup();
        let start = self.pos;
        let rem = &self.bytes[start..];
        let mut exact_len = None;
        let mut has_longer = false;
        for c in &cands {
            if rem.len() <= c.len() {
                if c.starts_with(rem) {
                    if rem.len() == c.len() {
                        exact_len = Some(c.len());
                    } else {
                        has_longer = true;
                    }
                }
            } else if rem.starts_with(c) {
                exact_len = Some(c.len());
            }
        }
        if let Some(len) = exact_len {
            if rem.len() == len && has_longer {
                return Ok(PrefixState::Incomplete);
            }
            self.pos = start + len;
            return Ok(PrefixState::Complete);
        }
        if has_longer {
            self.pos = self.bytes.len();
            return Ok(PrefixState::Incomplete);
        }
        Err(())
    }

    fn parse_string(&mut self) -> Result<(PrefixState, Option<String>), ()> {
        if self.pos >= self.bytes.len() {
            return Ok((PrefixState::Incomplete, None));
        }
        if self.bytes[self.pos] != b'"' {
            return Err(());
        }
        let start = self.pos;
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                let s: String = serde_json::from_slice(&self.bytes[start..self.pos]).map_err(|_| ())?;
                return Ok((PrefixState::Complete, Some(s)));
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Ok((PrefixState::Incomplete, None));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        let mut code = 0u16;
                        for _ in 0..4 {
                            if self.pos >= self.bytes.len() {
                                return Ok((PrefixState::Incomplete, None));
                            }
                            let c = self.bytes[self.pos];
                            let d = (c as char).to_digit(16).ok_or(())? as u16;
                            code = (code << 4) | d;
                            self.pos += 1;
                        }
                        if (0xd800..=0xdbff).contains(&code) {
                            if self.pos >= self.bytes.len() {
                                return Ok((PrefixState::Incomplete, None));
                            }
                            if self.bytes[self.pos] != b'\\' {
                                return Err(());
                            }
                            self.pos += 1;
                            if self.pos >= self.bytes.len() {
                                return Ok((PrefixState::Incomplete, None));
                            }
                            if self.bytes[self.pos] != b'u' {
                                return Err(());
                            }
                            self.pos += 1;
                            let mut low = 0u16;
                            for _ in 0..4 {
                                if self.pos >= self.bytes.len() {
                                    return Ok((PrefixState::Incomplete, None));
                                }
                                let c = self.bytes[self.pos];
                                let d = (c as char).to_digit(16).ok_or(())? as u16;
                                low = (low << 4) | d;
                                self.pos += 1;
                            }
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err(());
                            }
                        } else if (0xdc00..=0xdfff).contains(&code) {
                            return Err(());
                        }
                    }
                    _ => return Err(()),
                }
            } else if b < 0x20 {
                return Err(());
            } else if b < 0x80 {
                self.pos += 1;
            } else {
                // Validate complete or incomplete UTF-8 sequence.
                let width = match b {
                    0xc2..=0xdf => 2,
                    0xe0..=0xef => 3,
                    0xf0..=0xf4 => 4,
                    _ => return Err(()),
                };
                let avail = self.bytes.len() - self.pos;
                if avail < width {
                    // Check already-present bytes against valid UTF-8 prefix bounds.
                    let slice = &self.bytes[self.pos..];
                    if slice.len() >= 2 {
                        let b1 = slice[1];
                        let ok = match b {
                            0xe0 => (0xa0..=0xbf).contains(&b1),
                            0xed => (0x80..=0x9f).contains(&b1),
                            0xf0 => (0x90..=0xbf).contains(&b1),
                            0xf4 => (0x80..=0x8f).contains(&b1),
                            _ => (0x80..=0xbf).contains(&b1),
                        };
                        if !ok {
                            return Err(());
                        }
                    }
                    for &cont in slice.iter().skip(2) {
                        if !(0x80..=0xbf).contains(&cont) {
                            return Err(());
                        }
                    }
                    self.pos = self.bytes.len();
                    return Ok((PrefixState::Incomplete, None));
                }
                std::str::from_utf8(&self.bytes[self.pos..self.pos + width]).map_err(|_| ())?;
                self.pos += width;
            }
        }
        Ok((PrefixState::Incomplete, None))
    }

    fn parse_number(&mut self, integer_only: bool) -> Result<PrefixState, ()> {
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() {
            return Ok(PrefixState::Incomplete);
        }
        if self.bytes[self.pos] == b'0' {
            self.pos += 1;
        } else if (b'1'..=b'9').contains(&self.bytes[self.pos]) {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        } else {
            return Err(());
        }
        if self.pos >= self.bytes.len() {
            return Ok(PrefixState::Incomplete);
        }
        if !integer_only && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            if self.pos >= self.bytes.len() {
                return Ok(PrefixState::Incomplete);
            }
            if !self.bytes[self.pos].is_ascii_digit() {
                return Err(());
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos >= self.bytes.len() {
                return Ok(PrefixState::Incomplete);
            }
        }
        if !integer_only && matches!(self.bytes[self.pos], b'e' | b'E') {
            self.pos += 1;
            if self.pos >= self.bytes.len() {
                return Ok(PrefixState::Incomplete);
            }
            if matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Ok(PrefixState::Incomplete);
                }
            }
            if !self.bytes[self.pos].is_ascii_digit() {
                return Err(());
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos >= self.bytes.len() {
                return Ok(PrefixState::Incomplete);
            }
        }
        Ok(PrefixState::Complete)
    }

    fn parse_array(&mut self, schema: &Value) -> Result<PrefixState, ()> {
        if self.bytes[self.pos] != b'[' {
            return Err(());
        }
        self.pos += 1;
        if self.skip_ws() {
            return Ok(PrefixState::Incomplete);
        }
        if self.bytes[self.pos] == b']' {
            self.pos += 1;
            return Ok(PrefixState::Complete);
        }
        let item_schema = schema
            .get("items")
            .cloned()
            .unwrap_or_else(|| Value::Object(Default::default()));
        loop {
            if self.parse_value(&item_schema)? == PrefixState::Incomplete {
                return Ok(PrefixState::Incomplete);
            }
            if self.skip_ws() {
                return Ok(PrefixState::Incomplete);
            }
            match self.bytes[self.pos] {
                b',' => {
                    self.pos += 1;
                    if self.skip_ws() {
                        return Ok(PrefixState::Incomplete);
                    }
                }
                b']' => {
                    self.pos += 1;
                    return Ok(PrefixState::Complete);
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_object(&mut self, schema: &Value) -> Result<PrefixState, ()> {
        if self.bytes[self.pos] != b'{' {
            return Err(());
        }
        self.pos += 1;
        let props = schema.get("properties").and_then(Value::as_object);
        let req: HashSet<&str> = schema
            .get("required")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let add_allowed = schema
            .get("additionalProperties")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let mut seen = HashSet::new();

        if self.skip_ws() {
            return Ok(PrefixState::Incomplete);
        }
        if self.bytes[self.pos] == b'}' {
            if !req.is_empty() {
                return Err(());
            }
            self.pos += 1;
            return Ok(PrefixState::Complete);
        }

        loop {
            if !add_allowed
                && let Some(p_map) = props
                && seen.len() == p_map.len()
            {
                return Err(());
            }
            let key_start = self.pos;
            let (st, decoded_opt) = self.parse_string()?;
            if st == PrefixState::Incomplete {
                if !add_allowed && let Some(p_map) = props {
                    let typed = &self.bytes[key_start..];
                    let any_match = p_map.keys().any(|k| {
                        !seen.contains(k.as_str())
                            && serde_json::to_vec(k).unwrap().starts_with(typed)
                    });
                    if !any_match {
                        return Err(());
                    }
                }
                return Ok(PrefixState::Incomplete);
            }
            let key = decoded_opt.unwrap();
            let val_schema = if let Some(p_map) = props
                && let Some(sub) = p_map.get(&key)
            {
                if !add_allowed {
                    let raw_key = &self.bytes[key_start..self.pos];
                    if raw_key != serde_json::to_vec(&key).unwrap().as_slice() {
                        return Err(());
                    }
                    if !seen.insert(key.clone()) {
                        return Err(());
                    }
                } else {
                    seen.insert(key.clone());
                }
                sub.clone()
            } else if add_allowed {
                schema
                    .get("additionalProperties")
                    .filter(|v| v.is_object())
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Default::default()))
            } else {
                return Err(());
            };

            if self.skip_ws() {
                return Ok(PrefixState::Incomplete);
            }
            if self.bytes[self.pos] != b':' {
                return Err(());
            }
            self.pos += 1;
            if self.parse_value(&val_schema)? == PrefixState::Incomplete {
                return Ok(PrefixState::Incomplete);
            }
            if self.skip_ws() {
                return Ok(PrefixState::Incomplete);
            }
            match self.bytes[self.pos] {
                b',' => {
                    if !add_allowed && props.is_none_or(|m| seen.len() == m.len()) {
                        return Err(());
                    }
                    self.pos += 1;
                    if self.skip_ws() {
                        return Ok(PrefixState::Incomplete);
                    }
                }
                b'}' => {
                    if !req.iter().all(|r| seen.contains(*r)) {
                        return Err(());
                    }
                    self.pos += 1;
                    return Ok(PrefixState::Complete);
                }
                _ => return Err(()),
            }
        }
    }
}

fn validate_complete_value(val: &Value, schema: &Value) -> bool {
    if let Some(enum_arr) = schema.get("enum").and_then(Value::as_array) {
        return enum_arr.contains(val);
    }
    match schema.get("type").and_then(Value::as_str).unwrap_or("any") {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "string" => val.is_string(),
        "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
        "number" => val.is_number(),
        "array" => {
            let Some(arr) = val.as_array() else {
                return false;
            };
            let item_s = schema
                .get("items")
                .cloned()
                .unwrap_or_else(|| Value::Object(Default::default()));
            arr.iter().all(|el| validate_complete_value(el, &item_s))
        }
        "object" => {
            let Some(obj) = val.as_object() else {
                return false;
            };
            let props = schema.get("properties").and_then(Value::as_object);
            let add_ok = schema
                .get("additionalProperties")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if let Some(req) = schema.get("required").and_then(Value::as_array) {
                for r in req.iter().filter_map(Value::as_str) {
                    if !obj.contains_key(r) {
                        return false;
                    }
                }
            }
            for (k, v) in obj {
                if let Some(p) = props
                    && let Some(sub) = p.get(k)
                {
                    if !validate_complete_value(v, sub) {
                        return false;
                    }
                } else if !add_ok {
                    return false;
                }
            }
            true
        }
        _ => true,
    }
}

fn build_rich_vocab() -> (Vec<Vec<u8>>, u32) {
    let mut toks: Vec<Vec<u8>> = Vec::new();
    let eos = 0u32;
    toks.push(b"<|eos|>".to_vec());

    // All printable ASCII single-byte tokens + JSON whitespace bytes.
    for &ws in b" \t\n\r" {
        toks.push(vec![ws]);
    }
    for b in 0x21u8..=0x7eu8 {
        toks.push(vec![b]);
    }

    // Multi-char JSON literals, numbers, escapes, UTF-8 tokens, and XML tags.
    let multi: &[&str] = &[
        "{\"name\":\"",
        "\",\"count\":",
        "\",\"active\":",
        "\",\"tags\":[",
        "\",\"mode\":\"",
        "\",\"meta\":",
        "\"name\"",
        "\"count\"",
        "\"active\"",
        "\"tags\"",
        "\"mode\"",
        "\"meta\"",
        "\"extra\"",
        "true",
        "false",
        "null",
        "0",
        "1",
        "42",
        "-17",
        "0.25",
        "1e-3",
        "-0.5",
        "01",
        "1.",
        "\"fast\"",
        "\"safe\"",
        "\"turbo\"",
        "\"unknown\"",
        "\"",
        "\",",
        "\":",
        "},",
        "}],",
        "}]",
        "}}",
        "[]",
        "{}",
        "\\n",
        "\\t",
        "\\\"",
        "\\u0041",
        "\\uD83D\\uDE80",
        "\\uD800",
        "café",
        "東京",
        "𝄞",
        "alpha",
        "beta",
        "gamma",
        "123}",
        "true,",
        "false}",
        "null,",
        "<tool_call>",
        "<tool_call>\n",
        "</tool_call>",
        "\n</tool_call>",
        "<call>",
        "<tool>",
        "{\"fn\":",
        "\"get\"",
        "\"put\"",
        "\"ok\"",
        // Duplicate of "true" to exercise duplicate token handling in TokTrie.
        "true",
    ];
    for s in multi {
        toks.push(s.as_bytes().to_vec());
    }
    // Pad to >256 tokens with realistic word/number subwords.
    for i in 0..110 {
        toks.push(format!("tok_{i}").into_bytes());
    }
    assert!(toks.len() >= 256);
    (toks, eos)
}

#[test]
fn oracle_json_schema_automaton_vs_brute_force() {
    let (vocab, eos) = build_rich_vocab();
    let trie = Arc::new(TokTrie::build(vocab.clone(), vec![eos]).unwrap());

    assert_eq!(std::mem::size_of::<TrieNode>(), 8);
    assert_eq!(TrieNode::NO_TOKEN, 0x00ff_ffff);
    assert_eq!(TrieNode::PARENT_BITS, 10);

    let schema_str = r#"{
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "count": { "type": "integer" },
            "active": { "type": "boolean" },
            "mode": { "enum": ["fast", "safe", "turbo"] },
            "tags": { "type": "array", "items": { "type": "number" } },
            "meta": { "type": "null" }
        },
        "required": ["name", "count"],
        "additionalProperties": false
    }"#;
    let schema_val: Value = serde_json::from_str(schema_str).unwrap();

    let mut aut = JsonSchemaAutomaton::new(schema_str, Arc::clone(&trie)).unwrap();
    let mut mask = TokenBitmask::new(trie.vocab_size());

    // Scripted token sequence covering multi-char JSON literals, UTF-8, escapes, numbers, enum, array, null.
    let find_tok = |s: &str| -> u32 {
        vocab
            .iter()
            .position(|v| v.as_slice() == s.as_bytes())
            .unwrap() as u32
    };

    let sequence = [
        find_tok("{\"name\":\""),
        find_tok("café"),
        find_tok("𝄞"),
        find_tok("\\uD83D\\uDE80"),
        find_tok("\",\"count\":"),
        find_tok("42"),
        find_tok(","),
        find_tok("\"active\""),
        find_tok(":"),
        find_tok("true,"),
        find_tok("\"mode\""),
        find_tok(":"),
        find_tok("\"fast\""),
        find_tok(","),
        find_tok("\"tags\""),
        find_tok(":"),
        find_tok("["),
        find_tok("-0.5"),
        find_tok(","),
        find_tok("1e-3"),
        find_tok("]"),
        find_tok(","),
        find_tok("\"meta\""),
        find_tok(":"),
        find_tok("null"),
        find_tok("}"),
    ];

    let mut prefix: Vec<u8> = Vec::new();
    let mut snapshots: Vec<(StateId, usize)> = Vec::new();

    for &tok in &sequence {
        let accepting_now =
            NaivePrefixValidator::check_prefix(&prefix, &schema_val, true) == Ok(PrefixState::Complete);
        assert_eq!(aut.is_accepting(), accepting_now);
        let res = aut.compute_mask_into(&mut mask).unwrap();

        for (tid, tbytes) in vocab.iter().enumerate() {
            let expected = if tid as u32 == eos {
                accepting_now
            } else {
                let mut candidate = prefix.clone();
                candidate.extend_from_slice(tbytes);
                NaivePrefixValidator::check_prefix(&candidate, &schema_val, true).is_ok()
            };
            assert_eq!(
                mask.is_allowed(tid as u32),
                expected,
                "mask mismatch at prefix {:?} for token {:?} (id {})",
                String::from_utf8_lossy(&prefix),
                String::from_utf8_lossy(tbytes),
                tid
            );
        }
        if let MaskResult::ForcedTokens(ff) = res {
            assert_eq!(mask.count_allowed(), 1);
            assert!(mask.is_allowed(ff[0]));
        }

        snapshots.push((aut.snapshot(), prefix.len()));
        assert!(aut.try_accept_token(tok).unwrap());
        prefix.extend_from_slice(&vocab[tok as usize]);
    }

    // Complete document must accept EOS, parse with serde_json, and match schema.
    assert!(aut.is_accepting());
    aut.compute_mask_into(&mut mask).unwrap();
    assert!(mask.is_allowed(eos));
    assert!(!mask.is_allowed(find_tok("01")));
    assert!(!mask.is_allowed(find_tok("\"extra\"")));

    let final_str = std::str::from_utf8(&prefix).unwrap();
    let parsed: Value = serde_json::from_str(final_str).unwrap();
    assert!(validate_complete_value(&parsed, &schema_val));

    // Random snapshot/rollback fuzzing: rollback to any step, verify mask, and replay tail.
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..24 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let pick = (rng as usize) % snapshots.len();
        let (snap, plen) = snapshots[pick];
        aut.rollback_to(snap).unwrap();
        prefix.truncate(plen);

        aut.compute_mask_into(&mut mask).unwrap();
        for (tid, tbytes) in vocab.iter().enumerate() {
            let expected = if tid as u32 == eos {
                NaivePrefixValidator::check_prefix(&prefix, &schema_val, true)
                    == Ok(PrefixState::Complete)
            } else {
                let mut candidate = prefix.clone();
                candidate.extend_from_slice(tbytes);
                NaivePrefixValidator::check_prefix(&candidate, &schema_val, true).is_ok()
            };
            assert_eq!(mask.is_allowed(tid as u32), expected);
        }

        // Verify forward rollback to invalidated future snapshot fails closed.
        if pick + 1 < snapshots.len() {
            assert!(matches!(
                aut.rollback_to(snapshots[pick + 1].0),
                Err(VerifyError::InvalidRollback { .. })
            ));
        }

        for &t in &sequence[pick..] {
            assert!(aut.try_accept_token(t).unwrap());
            prefix.extend_from_slice(&vocab[t as usize]);
        }
    }

    // Test verify_draft_block: 2 valid tokens followed by an invalid integer token ("01").
    let (s0, _) = snapshots[0];
    aut.rollback_to(s0).unwrap();
    let draft = [
        find_tok("{\"name\":\""),
        find_tok("\",\"count\":"),
        find_tok("01"),
        find_tok("42"),
    ];
    let mut mask_rows = vec![TokenBitmask::new(trie.vocab_size()); draft.len()];
    let accepted = aut.verify_draft_block(&draft, &mut mask_rows).unwrap();
    assert_eq!(accepted, 2);
    assert!(mask_rows[0].is_allowed(draft[0]));
    assert!(mask_rows[1].is_allowed(draft[1]));
    assert!(!mask_rows[2].is_allowed(draft[2]));

    // Reject unpaired high surrogate completion without mutating state, and error on out-of-vocab token.
    aut.rollback_to(s0).unwrap();
    assert!(aut.try_accept_token(find_tok("{\"name\":\"")).unwrap());
    assert!(aut.try_accept_token(find_tok("\\uD800")).unwrap());
    let snap_before_invalid = aut.snapshot();
    assert!(!aut.try_accept_token(find_tok("\"")).unwrap());
    assert!(!aut.try_accept_token(find_tok("alpha")).unwrap());
    assert_eq!(aut.snapshot(), snap_before_invalid);
    assert!(matches!(
        aut.try_accept_token(9999),
        Err(VerifyError::InvalidToken(9999))
    ));

    // Compact-mode forced literal run and ForcedTokens multi-token lookahead check.
    let compact_schema = r#"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}"#;
    let mut compact = JsonSchemaAutomaton::with_options(
        compact_schema,
        Arc::clone(&trie),
        JsonSchemaOptions {
            allow_whitespace: false,
        },
    )
    .unwrap();
    assert_eq!(compact.forced_literal_bytes(), b"{\"name\":\"");

    let char_trie = Arc::new(
        TokTrie::from_strings(["<eos>", "{", "\"", "o", "k", ":", "1", "0", "}"], &[0]).unwrap(),
    );
    let enum_schema = r#"{"type":"object","properties":{"ok":{"enum":[1,10]}},"required":["ok"],"additionalProperties":false}"#;
    let mut ff_aut = JsonSchemaAutomaton::with_options(
        enum_schema,
        Arc::clone(&char_trie),
        JsonSchemaOptions {
            allow_whitespace: false,
        },
    )
    .unwrap();
    let mut ff_mask = TokenBitmask::new(char_trie.vocab_size());
    let ff_res = ff_aut.compute_mask_into(&mut ff_mask).unwrap();
    assert_eq!(ff_res, MaskResult::ForcedTokens(&[1, 2, 3, 4, 2, 5, 6]));
    for &t in &[1, 2, 3, 4, 2, 5, 6] {
        assert!(ff_aut.try_accept_token(t).unwrap());
    }
    assert!(!ff_aut.is_accepting());
    // At {"ok":1, either "0" (making 10) or "}" (ending with 1) is valid.
    ff_aut.compute_mask_into(&mut ff_mask).unwrap();
    assert!(ff_mask.is_allowed(7));
    assert!(ff_mask.is_allowed(8));
    assert!(!ff_mask.is_allowed(0));
    assert!(ff_aut.try_accept_token(8).unwrap());
    assert!(ff_aut.is_accepting());
    assert!(ff_aut.try_accept_token(0).unwrap());
    assert_eq!(
        ff_aut.compute_mask_into(&mut ff_mask).unwrap(),
        MaskResult::Terminated
    );

    // Terminate main automaton with EOS cleanly.
    aut.rollback_to(s0).unwrap();
    for &t in &sequence {
        assert!(aut.try_accept_token(t).unwrap());
    }
    assert!(aut.try_accept_token(eos).unwrap());
    assert_eq!(
        aut.compute_mask_into(&mut mask).unwrap(),
        MaskResult::Terminated
    );
    assert_eq!(mask.count_allowed(), 0);
}

#[test]
fn oracle_regex_gbnf_rollback() {
    let (vocab, eos) = build_rich_vocab();
    let trie = Arc::new(TokTrie::build(vocab.clone(), vec![eos]).unwrap());
    let find_tok = |s: &str| -> u32 {
        vocab
            .iter()
            .position(|v| v.as_slice() == s.as_bytes())
            .unwrap() as u32
    };

    // 1. GBNF XML <tool_call> + JSON branching grammar:
    //    Branches `"get"` (accepts integer) vs `"put"` (accepts boolean), both 5 bytes long!
    let gbnf = r#"
root ::= "<tool_call>\n" call "\n</tool_call>"
call ::= "{\"fn\":" ((" \"get\"," " \"arg\":" [0-9]+) | (" \"put\"," " \"arg\":" ("true" | "false"))) "}"
"#;
    let mut gbnf_aut = RegexGbnfAutomaton::from_gbnf(gbnf, Arc::clone(&trie)).unwrap();
    let mut mask_a = TokenBitmask::new(trie.vocab_size());
    let mut mask_b = TokenBitmask::new(trie.vocab_size());

    // Forced literal fast-forward for "<tool_call>\n{\"fn\": \""
    let forced = gbnf_aut.forced_literal_bytes();
    assert_eq!(forced, b"<tool_call>\n{\"fn\": \"");

    assert!(gbnf_aut.try_accept_token(find_tok("<tool_call>\n")).unwrap());
    assert!(gbnf_aut.try_accept_token(find_tok("{\"fn\":")).unwrap());
    assert!(gbnf_aut.try_accept_token(find_tok(" ")).unwrap());

    let branch_snap = gbnf_aut.snapshot();
    let tok_get = find_tok("\"get\"");
    let tok_put = find_tok("\"put\"");
    assert_eq!(vocab[tok_get as usize].len(), vocab[tok_put as usize].len());

    // Branch A: "get" -> comma + " \"arg\":" -> expects digits [0-9]+, NOT "true"!
    assert!(gbnf_aut.try_accept_token(tok_get).unwrap());
    let state_a = gbnf_aut.snapshot();
    assert!(gbnf_aut.try_accept_token(find_tok(",")).unwrap());
    assert!(gbnf_aut.try_accept_token(find_tok(" ")).unwrap());
    assert!(gbnf_aut.try_accept_token(find_tok("\"")).unwrap());
    for ch in ["a", "r", "g", "\"", ":"] {
        assert!(gbnf_aut.try_accept_token(find_tok(ch)).unwrap());
    }
    gbnf_aut.compute_mask_into(&mut mask_a).unwrap();
    assert!(mask_a.is_allowed(find_tok("42")));
    assert!(!mask_a.is_allowed(find_tok("true")));

    // O(1) rollback to branch_snap and advance along Branch B ("put") hitting exact same depth!
    gbnf_aut.rollback_to(branch_snap).unwrap();
    assert!(gbnf_aut.try_accept_token(tok_put).unwrap());
    let state_b = gbnf_aut.snapshot();
    assert_eq!(state_a, state_b);

    // Populate bias_cache at state_b, rollback to branch_snap, then verify zero aliasing back at state_a.
    gbnf_aut.compute_mask_into(&mut mask_b).unwrap();
    assert!(gbnf_aut.try_accept_token(find_tok(",")).unwrap());
    assert!(gbnf_aut.try_accept_token(find_tok(" ")).unwrap());
    assert!(gbnf_aut.try_accept_token(find_tok("\"")).unwrap());
    for ch in ["a", "r", "g", "\"", ":"] {
        assert!(gbnf_aut.try_accept_token(find_tok(ch)).unwrap());
    }
    gbnf_aut.compute_mask_into(&mut mask_b).unwrap();
    assert!(!mask_b.is_allowed(find_tok("42")));
    assert!(mask_b.is_allowed(find_tok("true")));

    // Complete Branch B and verify EOS.
    assert!(gbnf_aut.try_accept_token(find_tok("true")).unwrap());
    assert!(gbnf_aut.try_accept_token(find_tok("}")).unwrap());
    assert!(gbnf_aut.try_accept_token(find_tok("\n</tool_call>")).unwrap());
    assert!(gbnf_aut.is_accepting());
    assert!(gbnf_aut.try_accept_token(eos).unwrap());

    // Invalid future rollback must fail closed.
    let stale_state = StateId {
        token_depth: 99,
        byte_depth: 999,
    };
    assert!(matches!(
        gbnf_aut.rollback_to(stale_state),
        Err(VerifyError::InvalidRollback { .. })
    ));

    // 2. Regex DFA parity against regex::Regex + zero bias_cache aliasing across branches.
    let pat = r#"<tool_call>\s*(alpha|beta):[0-9]{2}</tool_call>"#;
    let re = regex::Regex::new(&format!("^(?:{pat})$")).unwrap();
    let mut re_aut = RegexGbnfAutomaton::from_regex(pat, Arc::clone(&trie)).unwrap();
    assert_eq!(re_aut.forced_literal_bytes(), b"<tool_call>");

    assert!(re_aut.try_accept_token(find_tok("<tool_call>")).unwrap());
    let re_branch = re_aut.snapshot();

    // Verify all tokens in trie at re_branch match regex feasibility.
    re_aut.compute_mask_into(&mut mask_a).unwrap();
    assert!(mask_a.is_allowed(find_tok("alpha")));
    assert!(mask_a.is_allowed(find_tok("beta")));
    assert!(!mask_a.is_allowed(find_tok("gamma")));

    assert!(re_aut.try_accept_token(find_tok("alpha")).unwrap());
    assert!(re_aut.try_accept_token(find_tok(":")).unwrap());
    assert!(re_aut.try_accept_token(find_tok("42")).unwrap());
    assert!(re_aut.try_accept_token(find_tok("</tool_call>")).unwrap());
    assert!(re_aut.is_accepting());
    assert!(re.is_match("<tool_call>alpha:42</tool_call>"));

    // Rollback to re_branch, take beta (4 bytes vs 5 bytes), verify mask doesn't alias.
    re_aut.rollback_to(re_branch).unwrap();
    assert!(re_aut.try_accept_token(find_tok("beta")).unwrap());
    re_aut.compute_mask_into(&mut mask_b).unwrap();
    assert!(mask_b.is_allowed(find_tok(":")));
    assert!(!mask_b.is_allowed(find_tok("a")));
}

#[test]
fn oracle_parity_4rung_verdicts_and_geometry_fail_closed() {
    // 1. ULP distances.
    assert_eq!(ulps_between(-0.0, 0.0), 0);
    assert_eq!(ulps_between(0.0, -0.0), 0);
    let one = 1.0f32;
    let one_plus = f32::from_bits(one.to_bits() + 1);
    assert_eq!(ulps_between(one, one_plus), 1);
    assert_eq!(
        ulps_between(-f32::MIN_POSITIVE, f32::MIN_POSITIVE),
        2 * (f32::MIN_POSITIVE.to_bits() as i64)
    );
    assert_eq!(ulps_between(f32::NAN, 1.0), i64::MAX);

    // 2. Softmax, KL, TV, Cosine, RelL2 invariants.
    assert_eq!(cosine_similarity(&[0.0, 0.0, 0.0], &[1.0, 2.0, 3.0]), 0.0);
    let p = softmax_f64(&[4.0, 2.0, 0.0]);
    let sum_p: f64 = p.iter().sum();
    assert!((sum_p - 1.0).abs() < 1e-12);
    assert_eq!(kl_divergence(&p, &p), 0.0);
    assert_eq!(total_variation(&p, &p), (0.0, 0.0));
    assert_eq!(rel_l2(&[3.0, 4.0], &[3.0, 4.0]), 0.0);

    // 3. Calibrated KL band spread + 4-rung Verdict ordering.
    assert!(Verdict::Match < Verdict::Drift);
    assert!(Verdict::Drift < Verdict::TieFlip);
    assert!(Verdict::TieFlip < Verdict::Wrong);
    assert_eq!(KL_NOISE, 1e-3);
    assert_eq!(KL_WRONG, 1e-2);

    let band = CalibrationBand::calibrate(&[1e-5, 4e-5, 7e-5], 0.01).unwrap();
    assert!((band.kl_spread.min - 1e-5).abs() < 1e-12);
    assert!((band.kl_spread.max - 7e-5).abs() < 1e-12);
    assert!((band.kl_spread.mean - 4e-5).abs() < 1e-12);

    // Match
    let r_match = compare_logits(&[10.0, 5.0, 1.0], &[10.001, 5.0, 1.0], &band, 0).unwrap();
    assert_eq!(r_match.verdict, Verdict::Match);
    assert_eq!(r_match.margin_row.clause, MarginClause::Preserved);

    // Drift (same argmax, KL between KL_NOISE and KL_WRONG)
    let r_drift = compare_logits(&[5.0, 4.0, 0.0], &[5.0, 4.18, 0.0], &band, 1).unwrap();
    assert_eq!(r_drift.verdict, Verdict::Drift);
    assert!(r_drift.kl_div > band.noise_kl && r_drift.kl_div <= band.wrong_kl);

    // TieFlip (near tie <= 0.01 in reference, argmax flips to contender, low KL)
    let r_tie = compare_logits(&[8.0, 7.995, 0.0], &[7.994, 8.0, 0.0], &band, 2).unwrap();
    assert_eq!(r_tie.verdict, Verdict::TieFlip);
    assert_eq!(r_tie.margin_row.clause, MarginClause::NearTieFlipped);

    // Wrong via decisive argmax flip despite moderate KL
    let r_wrong_flip = compare_logits(&[8.0, 7.5, 0.0], &[7.5, 8.0, 0.0], &band, 3).unwrap();
    assert_eq!(r_wrong_flip.verdict, Verdict::Wrong);
    assert_eq!(r_wrong_flip.margin_row.clause, MarginClause::DecisiveFlip);

    // 4. KvQualityGate (cos > 0.85, top5_overlap >= 2, argmax in top5).
    let gate = KvQualityGate::default();
    let ref_v = [10.0, 9.0, 8.0, 7.0, 6.0, 1.0, 0.0, -1.0];
    let ok_cand = [9.5, 9.1, 8.1, 6.8, 5.9, 1.1, 0.1, -0.9];
    assert!(gate.evaluate(&ref_v, &ok_cand).unwrap().passed);

    let bad_argmax = [1.0, 1.0, 1.0, 1.0, 1.0, 11.0, 0.0, -1.0];
    assert!(!gate.evaluate(&ref_v, &bad_argmax).unwrap().passed);

    let low_cos = [10.0, 9.0, 0.0, 0.0, 0.0, -10.0, -10.0, -10.0];
    assert!(!gate.evaluate(&ref_v, &low_cos).unwrap().passed);

    // 5. GeometryManifest fail-closed & compare_activation_dirs.
    assert!(GeometryManifest::from_kv_str("").is_err());
    assert!(GeometryManifest::from_kv_str("hidden_dim=512\n").is_err());

    let tmp_root: PathBuf = std::env::temp_dir().join(format!(
        "athanor_verify_parity_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root); // ignore: cleanup stale test dir if present
    let ref_dir = tmp_root.join("ref");
    let cand_dir = tmp_root.join("cand");
    fs::create_dir_all(&ref_dir).unwrap();
    fs::create_dir_all(&cand_dir).unwrap();

    let g_ref = GeometryManifest {
        hidden_dim: 512,
        n_heads: 8,
        n_kv_heads: 2,
        head_dim: 64,
        n_rot: 64,
        rope_theta: 10_000.0,
        sliding_window: 0,
        quant_scheme: "bf16".into(),
    };
    let g_cand_ok = GeometryManifest {
        quant_scheme: "q8_0".into(),
        ..g_ref.clone()
    };
    fs::write(ref_dir.join("geometry.manifest"), g_ref.to_kv_string()).unwrap();
    fs::write(cand_dir.join("geometry.manifest"), g_cand_ok.to_kv_string()).unwrap();

    let logits_ref = [10.0f32, 5.0, 2.0, 1.0];
    let logits_cand = [10.0005f32, 5.0002, 2.0, 1.0];
    let write_f32s = |path: PathBuf, vals: &[f32]| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, bytes).unwrap();
    };
    write_f32s(ref_dir.join("step0_logits.bin"), &logits_ref);
    write_f32s(cand_dir.join("step0_logits.bin"), &logits_cand);
    fs::write(
        ref_dir.join("manifest.tsv"),
        "name\tfile\tlen\nstep0_logits\tstep0_logits.bin\t4\n",
    )
    .unwrap();
    fs::write(
        cand_dir.join("manifest.tsv"),
        "name\tfile\tlen\nstep0_logits\tstep0_logits.bin\t4\n",
    )
    .unwrap();

    let dir_rep = compare_activation_dirs(&ref_dir, &cand_dir, Some(&g_ref), &band).unwrap();
    assert_eq!(dir_rep.worst_verdict, Verdict::Match);
    assert_eq!(dir_rep.rows.len(), 1);

    // Corrupt candidate tensor bytes AND mismatch geometry: must fail with GeometryError BEFORE float checks!
    fs::write(cand_dir.join("step0_logits.bin"), b"bad").unwrap();
    let g_mismatch = GeometryManifest {
        n_kv_heads: 4,
        ..g_cand_ok
    };
    fs::write(cand_dir.join("geometry.manifest"), g_mismatch.to_kv_string()).unwrap();
    let err = compare_activation_dirs(&ref_dir, &cand_dir, None, &band).unwrap_err();
    assert!(matches!(err, VerifyError::GeometryError(_)));

    // Missing geometry manifest fails closed.
    fs::remove_file(cand_dir.join("geometry.manifest")).unwrap();
    let err_missing = compare_activation_dirs(&ref_dir, &cand_dir, None, &band).unwrap_err();
    assert!(matches!(err_missing, VerifyError::GeometryError(_)));

    let _ = fs::remove_dir_all(&tmp_root); // ignore: cleanup temp test dir
}

#[test]
fn oracle_bench_guard_and_cell_tracker() {
    // 1. greedy_pick checks.
    assert_eq!(greedy_pick(&[f32::NEG_INFINITY, 1.5, 3.25, 2.0]).unwrap(), 2);
    assert!(greedy_pick(&[0.0, f32::NAN, 1.0]).is_err());
    assert!(greedy_pick(&[f32::NEG_INFINITY, f32::NEG_INFINITY]).is_err());
    assert!(greedy_pick(&[]).is_err());

    // 2. WorkloadDigest + BenchGuard checks.
    let cfg = DecodeBenchConfig {
        max_new_tokens: 32,
        temperature: 0.0,
        top_p: 1.0,
        batch_size: 1,
        seed: 7,
    };
    let prompt = [1u32, 42, 99];
    let output = [10u32, 20, 30];
    let d1 = WorkloadDigest::compute(&prompt, &output, &cfg);
    let d2 = WorkloadDigest::compute(&prompt, &output, &cfg);
    let d_diff = WorkloadDigest::compute(&[1, 42, 98], &output, &cfg);
    assert_eq!(d1, d2);
    assert_ne!(d1, d_diff);

    let cold_probe = CacheProbe {
        seq_len: 0,
        k_width: 256,
        v_width: 256,
        positions: Vec::new(),
        host_kv_checked: true,
    };
    let rep_ok = BenchRepInput {
        sample: BenchSample {
            cold_start_ms: 12.0,
            ttft_ms: 4.5,
            decode_tps: 145.0,
            prefill_tps: 1200.0,
            greedy_tokens: output.to_vec(),
        },
        cache_probe: cold_probe.clone(),
        digest: d1,
    };

    let receipt = BenchGuard::validate(WARMUP_REPS, true, &[rep_ok.clone(), rep_ok.clone()]).unwrap();
    assert_eq!(receipt.reps, 2);
    let json = receipt.to_json().unwrap();
    assert!(json.contains("\"decode_tps\": 145.0"));
    let csv = receipt.to_csv();
    assert!(csv.contains("rep,digest,cold_start_ms"));

    // Un-warmed / un-discarded warmup rejected.
    assert!(BenchGuard::validate(0, true, std::slice::from_ref(&rep_ok)).is_err());
    assert!(BenchGuard::validate(WARMUP_REPS, false, std::slice::from_ref(&rep_ok)).is_err());

    // Warm KV cache rejected.
    let mut warm_rep = rep_ok.clone();
    warm_rep.cache_probe.seq_len = 16;
    assert!(BenchGuard::validate(WARMUP_REPS, true, &[warm_rep]).is_err());

    let mut unchecked_rep = rep_ok.clone();
    unchecked_rep.cache_probe.host_kv_checked = false;
    assert!(BenchGuard::validate(WARMUP_REPS, true, &[unchecked_rep]).is_err());

    // Zero or non-finite rate rejected.
    let mut zero_rate = rep_ok.clone();
    zero_rate.sample.decode_tps = 0.0;
    assert!(BenchGuard::validate(WARMUP_REPS, true, &[zero_rate]).is_err());

    // Mismatched WorkloadDigest or greedy outputs rejected.
    let mut diff_digest = rep_ok.clone();
    diff_digest.digest = d_diff;
    assert!(BenchGuard::validate(WARMUP_REPS, true, &[rep_ok.clone(), diff_digest]).is_err());

    let mut diff_greedy = rep_ok.clone();
    diff_greedy.sample.greedy_tokens = vec![10, 20, 31];
    assert!(BenchGuard::validate(WARMUP_REPS, true, &[rep_ok, diff_greedy]).is_err());

    // 3. CellTracker --only, --fast, and --require-manifest gate.
    let specs = vec![
        CellSpec {
            name: "q4k_gemv".into(),
            required: true,
        },
        CellSpec {
            name: "rmsnorm_f32".into(),
            required: true,
        },
        CellSpec {
            name: "slow_exhaustive_rope".into(),
            required: false,
        },
    ];

    // --only filtering out a required cell must fail closed under --require-manifest.
    let cfg_only_req = CellRunConfig::from_args(&["--only", "q4k", "--require-manifest"]).unwrap();
    let mut t_fail = CellTracker::new(specs.clone(), cfg_only_req).unwrap();
    for s in &specs {
        t_fail.run_cell(&s.name, || Ok(())).unwrap();
    }
    let err = t_fail.finish().unwrap_err();
    assert!(matches!(err, VerifyError::MissingRequiredCells(ref m) if m == &vec!["rmsnorm_f32".to_string()]));

    // --fast + --require-manifest skips optional cells cleanly while passing all required cells.
    let cfg_fast_req = CellRunConfig::from_args(&["--fast", "--require-manifest"]).unwrap();
    let mut t_ok = CellTracker::new(specs.clone(), cfg_fast_req).unwrap();
    for s in &specs {
        t_ok.run_cell(&s.name, || Ok(())).unwrap();
    }
    let report = t_ok.finish().unwrap();
    assert_eq!(report.passed, 2);
    assert_eq!(report.skipped, 1);
    assert!(report.all_passed());

    // Failing cell is counted accurately.
    let mut t_err = CellTracker::new(specs, CellRunConfig::default()).unwrap();
    t_err.record("q4k_gemv", CellOutcome::Pass, 0.2).unwrap();
    t_err
        .record("rmsnorm_f32", CellOutcome::Fail("ulps exceeded".into()), 0.5)
        .unwrap();
    let rep_fail = t_err.finish().unwrap();
    assert_eq!(rep_fail.failed, 1);
    assert!(!rep_fail.all_passed());

    // 4. LayerTap atomic seam + RAII TapGuard.
    let tap = LayerTap::new();
    assert!(!tap.is_enabled());
    let captured = Arc::new(Mutex::new(Vec::<(String, Vec<f32>)>::new()));
    let cap_clone = Arc::clone(&captured);
    {
        let _guard = tap.install(Arc::new(move |name, vals| {
            cap_clone
                .lock()
                .unwrap()
                .push((name.to_string(), vals.to_vec()));
        }));
        assert!(tap.is_enabled());
        tap.emit("layer0.attn", &[1.0, 2.0]);
    }
    assert!(!tap.is_enabled());
    tap.emit("layer1.attn", &[3.0, 4.0]);
    let items = captured.lock().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].0, "layer0.attn");
    assert_eq!(items[0].1, vec![1.0, 2.0]);
}

#[test]
fn hidden_states_vector_parity_verdicts() {
    let base = vec![1.0f32, -2.0, 3.5, 0.25];
    let exact = compare_hidden_states(&base, &[1.0, -2.0001, 3.5, 0.2501]).unwrap();
    assert_eq!(exact.verdict, Verdict::Match);
    assert!(exact.cosine_sim > 0.9999);

    let drift = compare_hidden_states(&base, &[0.95, -2.05, 3.4, 0.45]).unwrap();
    assert_eq!(drift.verdict, Verdict::Drift);
    assert!(drift.cosine_sim >= 0.97 && drift.cosine_sim < 0.999);

    let wrong = compare_hidden_states(&base, &[-1.0, 2.0, -3.5, 0.25]).unwrap();
    assert_eq!(wrong.verdict, Verdict::Wrong);
    assert!(compare_hidden_states(&base, &[1.0, f32::NAN, 3.5, 0.25]).is_err());
}
