use crate::checkpoint::{GgufArchive, QuantError};
use athanor_ir::model::GgufMetaValue;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

pub struct Tokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    str_to_id: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    added_tokens: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    byte_tokens: [Option<u32>; 256],
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    byte_level: bool,
    uses_metaspace: bool,
    raw_byte_mode: bool,
}

impl Tokenizer {
    pub fn byte_fallback_default(vocab_size: usize) -> Self {
        let mut id_to_bytes = Vec::with_capacity(vocab_size.max(256));
        let mut str_to_id = HashMap::new();
        let mut byte_tokens = [None; 256];
        let mut special_ids = HashSet::new();

        let (bos_id, eos_id) = if vocab_size >= 259 {
            id_to_bytes.push(b"<unk>".to_vec());
            id_to_bytes.push(b"<s>".to_vec());
            id_to_bytes.push(b"</s>".to_vec());
            str_to_id.insert("<unk>".into(), 0);
            str_to_id.insert("<s>".into(), 1);
            str_to_id.insert("</s>".into(), 2);
            special_ids.insert(0);
            special_ids.insert(1);
            special_ids.insert(2);
            for b in 0u8..=255u8 {
                let id = 3 + b as u32;
                id_to_bytes.push(vec![b]);
                byte_tokens[b as usize] = Some(id);
            }
            for id in 259..vocab_size {
                id_to_bytes.push(format!("<extra_{id}>").into_bytes());
                special_ids.insert(id as u32);
            }
            (Some(1), Some(2))
        } else {
            let eff = vocab_size.max(1);
            for i in 0..eff {
                if i < 256 {
                    id_to_bytes.push(vec![i as u8]);
                    byte_tokens[i] = Some(i as u32);
                } else {
                    id_to_bytes.push(Vec::new());
                }
            }
            let bos = (eff > 1).then_some(1u32);
            let eos = (eff > 2).then_some(2u32);
            if let Some(b) = bos {
                special_ids.insert(b);
            }
            if let Some(e) = eos {
                special_ids.insert(e);
            }
            (bos, eos)
        };

        Self {
            id_to_bytes,
            str_to_id,
            merges: HashMap::new(),
            added_tokens: Vec::new(),
            special_ids,
            byte_tokens,
            bos_id,
            eos_id,
            byte_level: false,
            uses_metaspace: false,
            raw_byte_mode: true,
        }
    }

    pub fn from_hf_file(path: impl AsRef<Path>) -> Result<Self, QuantError> {
        let raw = fs::read_to_string(path)?;
        Self::from_hf_json(&raw)
    }

    pub fn open_model_dir(dir: &Path) -> Result<Option<Self>, QuantError> {
        for rel in ["tokenizer.json", "tokenizer-compat/tokenizer.json"] {
            let p = dir.join(rel);
            if p.is_file() {
                return Self::from_hf_file(&p).map(Some);
            }
        }
        Ok(None)
    }

    pub fn from_hf_json(raw: &str) -> Result<Self, QuantError> {
        let root: Value = serde_json::from_str(raw)?;
        let model = root
            .get("model")
            .and_then(Value::as_object)
            .ok_or_else(|| QuantError::InvalidHeader("tokenizer.json missing model object".into()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| QuantError::InvalidHeader("tokenizer.json missing model.vocab".into()))?;

        let byte_level = json_has_byte_level(root.get("pre_tokenizer"))
            || json_has_byte_level(root.get("decoder"));

        let mut max_id = 0usize;
        for val in vocab_obj.values() {
            let id = val
                .as_u64()
                .ok_or_else(|| QuantError::InvalidHeader("non-integer token id in vocab".into()))?;
            max_id = max_id.max(id as usize);
        }

        let added_arr = root
            .get("added_tokens")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for item in added_arr {
            if let Some(id) = item.get("id").and_then(Value::as_u64) {
                max_id = max_id.max(id as usize);
            }
        }

        let mut raw_tokens = vec![String::new(); max_id + 1];
        let mut str_to_id = HashMap::with_capacity(vocab_obj.len() + added_arr.len());
        let mut uses_metaspace = false;

        for (tok, val) in vocab_obj {
            let id = val.as_u64().unwrap() as usize;
            if tok.contains('\u{2581}') {
                uses_metaspace = true;
            }
            raw_tokens[id] = tok.clone();
            str_to_id.insert(tok.clone(), id as u32);
        }

        let mut added_tokens = Vec::new();
        let mut special_ids = HashSet::new();
        let mut bos_id = None;
        let mut eos_id = None;

        for item in added_arr {
            let Some(id_u64) = item.get("id").and_then(Value::as_u64) else {
                continue;
            };
            let Some(content) = item.get("content").and_then(Value::as_str) else {
                continue;
            };
            let id = id_u64 as u32;
            raw_tokens[id as usize] = content.to_string();
            str_to_id.insert(content.to_string(), id);
            added_tokens.push((content.to_string(), id));
            if item.get("special").and_then(Value::as_bool).unwrap_or(false) {
                special_ids.insert(id);
            }
            match content {
                "<|begin_of_text|>" | "<s>" | "<bos>" | "<|startoftext|>" if bos_id.is_none() => {
                    bos_id = Some(id);
                }
                "<|end_of_text|>" | "</s>" | "<eos>" | "<|endoftext|>" if eos_id.is_none() => {
                    eos_id = Some(id);
                }
                _ => {}
            }
        }

        if bos_id.is_none() {
            for name in ["<|begin_of_text|>", "<s>", "<bos>"] {
                if let Some(&id) = str_to_id.get(name) {
                    bos_id = Some(id);
                    special_ids.insert(id);
                    break;
                }
            }
        }
        if eos_id.is_none() {
            for name in ["<|end_of_text|>", "</s>", "<eos>", "<|endoftext|>"] {
                if let Some(&id) = str_to_id.get(name) {
                    eos_id = Some(id);
                    special_ids.insert(id);
                    break;
                }
            }
        }

        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let merges = parse_hf_merges(model.get("merges"), &str_to_id)?;
        let (id_to_bytes, byte_tokens) =
            build_byte_tables(&raw_tokens, &str_to_id, &special_ids, byte_level, uses_metaspace);

        Ok(Self {
            id_to_bytes,
            str_to_id,
            merges,
            added_tokens,
            special_ids,
            byte_tokens,
            bos_id,
            eos_id,
            byte_level,
            uses_metaspace,
            raw_byte_mode: false,
        })
    }

    pub fn from_gguf(archive: &GgufArchive) -> Result<Self, QuantError> {
        let tokens = archive
            .kv_string_array("tokenizer.ggml.tokens")
            .ok_or_else(|| QuantError::InvalidHeader("GGUF missing tokenizer.ggml.tokens".into()))?;
        let model_kind = archive
            .kv_metadata()
            .get("tokenizer.ggml.model")
            .and_then(GgufMetaValue::as_str)
            .unwrap_or("llama");
        let byte_level = model_kind == "gpt2";

        let mut str_to_id = HashMap::with_capacity(tokens.len());
        let mut uses_metaspace = false;
        for (idx, tok) in tokens.iter().enumerate() {
            if tok.contains('\u{2581}') {
                uses_metaspace = true;
            }
            str_to_id.insert(tok.clone(), idx as u32);
        }

        let raw_bos_id = archive
            .kv_metadata()
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufMetaValue::as_u32);
        let add_bos = archive
            .kv_metadata()
            .get("tokenizer.ggml.add_bos_token")
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(true);
        let bos_id = if add_bos { raw_bos_id } else { None };
        let mut eos_id = archive
            .kv_metadata()
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufMetaValue::as_u32);
        if eos_id.is_none() {
            for name in ["<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>", "<eos>"] {
                if let Some(&id) = str_to_id.get(name) {
                    eos_id = Some(id);
                    break;
                }
            }
        }

        let mut special_ids = HashSet::new();
        let mut added_tokens = Vec::new();
        if let Some(b) = raw_bos_id {
            special_ids.insert(b);
            if let Some(s) = tokens.get(b as usize) {
                added_tokens.push((s.clone(), b));
            }
        }
        if let Some(e) = eos_id {
            special_ids.insert(e);
            if let Some(s) = tokens.get(e as usize) {
                added_tokens.push((s.clone(), e));
            }
        }
        for (idx, tok) in tokens.iter().enumerate() {
            let is_ctrl = (tok.starts_with("<|") && tok.ends_with("|>") && tok.len() >= 4)
                || tok == "<s>"
                || tok == "</s>"
                || tok == "<bos>"
                || tok == "<eos>"
                || tok == "<unk>";
            if is_ctrl && special_ids.insert(idx as u32) {
                added_tokens.push((tok.clone(), idx as u32));
            }
        }
        added_tokens.sort_by_key(|item| item.1);
        added_tokens.dedup_by(|a, b| a.1 == b.1);
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merges = HashMap::new();
        if let Some(merge_lines) = archive.kv_string_array("tokenizer.ggml.merges") {
            for (rank, line) in merge_lines.iter().enumerate() {
                if let Some((l_str, r_str)) = split_merge_pair(line, &str_to_id)
                    && let (Some(&l_id), Some(&r_id)) = (str_to_id.get(l_str), str_to_id.get(r_str))
                    && let Some(&m_id) = str_to_id.get(&format!("{l_str}{r_str}"))
                {
                    merges.insert((l_id, r_id), (rank as u32, m_id));
                }
            }
        }

        let (id_to_bytes, byte_tokens) =
            build_byte_tables(tokens, &str_to_id, &special_ids, byte_level, uses_metaspace);

        Ok(Self {
            id_to_bytes,
            str_to_id,
            merges,
            added_tokens,
            special_ids,
            byte_tokens,
            bos_id,
            eos_id,
            byte_level,
            uses_metaspace,
            raw_byte_mode: false,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.id_to_bytes.get(id as usize).map(Vec::as_slice)
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && let Some(bos) = self.bos_id {
            out.push(bos);
        }
        if text.is_empty() {
            return out;
        }

        let mut pos = 0usize;
        while pos < text.len() {
            let mut next_match: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.added_tokens {
                if tok.is_empty() {
                    continue;
                }
                if let Some(rel) = text[pos..].find(tok.as_str()) {
                    let abs = pos + rel;
                    let replace = match next_match {
                        None => true,
                        Some((best_abs, best_len, _)) => {
                            abs < best_abs || (abs == best_abs && tok.len() > best_len)
                        }
                    };
                    if replace {
                        next_match = Some((abs, tok.len(), *id));
                    }
                }
            }

            if let Some((match_start, match_len, tok_id)) = next_match {
                if match_start > pos {
                    self.encode_bpe_segment(&text[pos..match_start], &mut out);
                }
                out.push(tok_id);
                pos = match_start + match_len;
            } else {
                self.encode_bpe_segment(&text[pos..], &mut out);
                break;
            }
        }
        out
    }

    fn encode_bpe_segment(&self, seg: &str, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        if self.byte_level {
            for chunk in split_byte_level_chunks(seg) {
                self.encode_single_chunk(chunk, out);
            }
        } else {
            self.encode_single_chunk(seg, out);
        }
    }

    fn encode_single_chunk(&self, seg: &str, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        let mut ids = Vec::<u32>::with_capacity(seg.len());
        if self.byte_level {
            for &b in seg.as_bytes() {
                if let Some(id) = self.byte_tokens[b as usize] {
                    ids.push(id);
                } else {
                    let ch = gpt2_byte_to_char(b);
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    if let Some(&id) = self.str_to_id.get(s) {
                        ids.push(id);
                    }
                }
            }
        } else if self.uses_metaspace {
            let normalized = seg.replace(' ', "\u{2581}");
            for ch in normalized.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.str_to_id.get(s) {
                    ids.push(id);
                } else {
                    for &b in s.as_bytes() {
                        if let Some(bid) = self.byte_tokens[b as usize] {
                            ids.push(bid);
                        }
                    }
                }
            }
        } else if self.raw_byte_mode {
            for &b in seg.as_bytes() {
                if let Some(bid) = self.byte_tokens[b as usize] {
                    ids.push(bid);
                }
            }
        } else {
            for ch in seg.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.str_to_id.get(s) {
                    ids.push(id);
                } else {
                    for &b in s.as_bytes() {
                        if let Some(bid) = self.byte_tokens[b as usize] {
                            ids.push(bid);
                        }
                    }
                }
            }
        }

        if !self.merges.is_empty() {
            while ids.len() >= 2 {
                let mut best: Option<(u32, u32, u32, u32)> = None;
                for w in ids.windows(2) {
                    if let Some(&(rank, merged)) = self.merges.get(&(w[0], w[1]))
                        && best.is_none_or(|b| rank < b.0)
                    {
                        best = Some((rank, w[0], w[1], merged));
                    }
                }
                let Some((_, left, right, merged)) = best else {
                    break;
                };
                let mut write = 0usize;
                let mut read = 0usize;
                while read < ids.len() {
                    if read + 1 < ids.len() && ids[read] == left && ids[read + 1] == right {
                        ids[write] = merged;
                        write += 1;
                        read += 2;
                    } else {
                        ids[write] = ids[read];
                        write += 1;
                        read += 1;
                    }
                }
                ids.truncate(write);
            }
        }

        out.extend_from_slice(&ids);
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            if self.special_ids.contains(&id) {
                continue;
            }
            if let Some(tok_bytes) = self.id_to_bytes.get(id as usize) {
                bytes.extend_from_slice(tok_bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn json_has_byte_level(val: Option<&Value>) -> bool {
    let Some(v) = val else {
        return false;
    };
    if v.get("type").and_then(Value::as_str) == Some("ByteLevel") {
        return true;
    }
    if let Some(arr) = v.get("pretokenizers").and_then(Value::as_array) {
        return arr.iter().any(|item| json_has_byte_level(Some(item)));
    }
    if let Some(arr) = v.get("decoders").and_then(Value::as_array) {
        return arr.iter().any(|item| json_has_byte_level(Some(item)));
    }
    false
}

fn parse_hf_merges(
    merges_val: Option<&Value>,
    str_to_id: &HashMap<String, u32>,
) -> Result<HashMap<(u32, u32), (u32, u32)>, QuantError> {
    let Some(arr) = merges_val.and_then(Value::as_array) else {
        return Ok(HashMap::new());
    };
    let mut merges = HashMap::with_capacity(arr.len());
    for (rank, entry) in arr.iter().enumerate() {
        let pair = match entry {
            Value::String(s) => split_merge_pair(s, str_to_id),
            Value::Array(pair_arr) if pair_arr.len() == 2 => {
                pair_arr[0].as_str().zip(pair_arr[1].as_str())
            }
            _ => {
                return Err(QuantError::InvalidHeader(
                    "invalid merge entry in tokenizer.json".into(),
                ));
            }
        };
        if let Some((l_str, r_str)) = pair
            && let (Some(&l_id), Some(&r_id)) = (str_to_id.get(l_str), str_to_id.get(r_str))
            && let Some(&m_id) = str_to_id.get(&format!("{l_str}{r_str}"))
        {
            merges.insert((l_id, r_id), (rank as u32, m_id));
        }
    }
    Ok(merges)
}

fn split_merge_pair<'a>(s: &'a str, str_to_id: &HashMap<String, u32>) -> Option<(&'a str, &'a str)> {
    if let Some((l, r)) = s.split_once(' ')
        && str_to_id.contains_key(l)
        && str_to_id.contains_key(r)
    {
        return Some((l, r));
    }
    for (idx, ch) in s.char_indices() {
        if ch == ' ' {
            let l = &s[..idx];
            let r = &s[idx + 1..];
            if str_to_id.contains_key(l) && str_to_id.contains_key(r) {
                return Some((l, r));
            }
        }
    }
    s.split_once(' ')
}

fn build_byte_tables(
    raw_tokens: &[String],
    str_to_id: &HashMap<String, u32>,
    special_ids: &HashSet<u32>,
    byte_level: bool,
    uses_metaspace: bool,
) -> (Vec<Vec<u8>>, [Option<u32>; 256]) {
    let mut id_to_bytes = Vec::with_capacity(raw_tokens.len());
    let mut byte_tokens = [None; 256];

    for (idx, tok) in raw_tokens.iter().enumerate() {
        let id = idx as u32;
        if special_ids.contains(&id) {
            id_to_bytes.push(tok.as_bytes().to_vec());
            continue;
        }
        let parsed_hex = tok
            .strip_prefix("<0x")
            .and_then(|s| s.strip_suffix('>'))
            .filter(|h| h.len() == 2)
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        if let Some(b) = parsed_hex {
            byte_tokens[b as usize] = Some(id);
            id_to_bytes.push(vec![b]);
        } else if byte_level {
            let mut decoded = Vec::with_capacity(tok.len());
            let mut all_gpt2 = true;
            for ch in tok.chars() {
                if let Some(b) = gpt2_char_to_byte(ch) {
                    decoded.push(b);
                } else {
                    all_gpt2 = false;
                    let mut buf = [0u8; 4];
                    decoded.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            if all_gpt2 && decoded.len() == 1 {
                byte_tokens[decoded[0] as usize] = Some(id);
            }
            id_to_bytes.push(decoded);
        } else if uses_metaspace {
            id_to_bytes.push(tok.replace('\u{2581}', " ").into_bytes());
        } else {
            id_to_bytes.push(tok.as_bytes().to_vec());
        }
    }

    if byte_level {
        for b in 0u8..=255u8 {
            if byte_tokens[b as usize].is_none() {
                let mut buf = [0u8; 4];
                let s = gpt2_byte_to_char(b).encode_utf8(&mut buf);
                if let Some(&id) = str_to_id.get(s) {
                    byte_tokens[b as usize] = Some(id);
                }
            }
        }
    }

    (id_to_bytes, byte_tokens)
}

// GPT-2 bytes_to_unicode bijection: printable/latin1 bytes stay identity; remaining 68 bytes map to U+0100..U+0143.
fn gpt2_byte_to_char(b: u8) -> char {
    match b {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
        _ => {
            let mut offset = 0u32;
            for x in 0u8..b {
                if !matches!(x, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
                    offset += 1;
                }
            }
            char::from_u32(256 + offset).unwrap()
        }
    }
}

fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let code = ch as u32;
    if code <= 0xFF {
        let b = code as u8;
        if matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
            return Some(b);
        }
        return None;
    }
    if (256..324).contains(&code) {
        let target = code - 256;
        let mut offset = 0u32;
        for b in 0u8..=255u8 {
            if !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
                if offset == target {
                    return Some(b);
                }
                offset += 1;
            }
        }
    }
    None
}

fn split_byte_level_chunks(seg: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut i = 0usize;
    let bytes = seg.as_bytes();
    while i < seg.len() {
        let ch = seg[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if ch == ' ' && i + 1 < seg.len() {
            let next_ch = seg[i + 1..].chars().next().unwrap();
            if !next_ch.is_whitespace() {
                let mut end = i + 1 + next_ch.len_utf8();
                let want_alnum = next_ch.is_alphanumeric();
                while end < seg.len() {
                    let c = seg[end..].chars().next().unwrap();
                    if want_alnum {
                        if !c.is_alphanumeric() {
                            break;
                        }
                    } else if c.is_whitespace() || c.is_alphanumeric() {
                        break;
                    }
                    end += c.len_utf8();
                }
                chunks.push(&seg[i..end]);
                i = end;
                continue;
            }
        }
        if ch.is_alphanumeric() {
            let mut end = i + ch_len;
            while end < seg.len() {
                let c = seg[end..].chars().next().unwrap();
                if !c.is_alphanumeric() {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&seg[i..end]);
            i = end;
        } else if ch.is_whitespace() {
            let mut end = i + ch_len;
            while end < seg.len() {
                let c = seg[end..].chars().next().unwrap();
                if !c.is_whitespace() {
                    break;
                }
                if c == ' ' && end + 1 < bytes.len() {
                    let after = seg[end + 1..].chars().next().unwrap();
                    if !after.is_whitespace() {
                        break;
                    }
                }
                end += c.len_utf8();
            }
            chunks.push(&seg[i..end]);
            i = end;
        } else {
            let mut end = i + ch_len;
            while end < seg.len() {
                let c = seg[end..].chars().next().unwrap();
                if c.is_whitespace() || c.is_alphanumeric() {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(&seg[i..end]);
            i = end;
        }
    }
    chunks
}

