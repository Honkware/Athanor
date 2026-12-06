use crate::VerifyError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StateId {
    pub token_depth: u32,
    pub byte_depth: u32,
}

// SOURCE_REF: guidance-ai/llguidance/toktrie/src/toktrie.rs
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrieNode {
    pub bits: u32,
    pub bits2: u32,
}

const _: () = assert!(std::mem::size_of::<TrieNode>() == 8);

impl TrieNode {
    pub const NO_TOKEN: u32 = 0x00ff_ffff;
    pub const PARENT_BITS: u32 = 10;
    const SUBTREE_MAX: usize = (1 << (32 - Self::PARENT_BITS)) - 1;
    const PARENT_MAX: usize = (1 << Self::PARENT_BITS) - 1;

    pub fn new(byte: u8, token_id: u32, subtree_size: u32, parent_delta: u32) -> Self {
        debug_assert!(token_id <= Self::NO_TOKEN);
        let bits = (token_id << 8) | (byte as u32);
        let clamped_parent = parent_delta.min(Self::PARENT_MAX as u32);
        let bits2 = (subtree_size << Self::PARENT_BITS) | clamped_parent;
        Self { bits, bits2 }
    }

    #[inline]
    pub const fn byte(self) -> u8 {
        (self.bits & 0xff) as u8
    }

    #[inline]
    pub const fn token_id(self) -> u32 {
        self.bits >> 8
    }

    #[inline]
    pub const fn subtree_size(self) -> usize {
        (self.bits2 >> Self::PARENT_BITS) as usize
    }

    #[inline]
    pub const fn parent_delta(self) -> usize {
        (self.bits2 & (Self::PARENT_MAX as u32)) as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenBitmask {
    vocab_size: usize,
    data_words: usize,
    // Extra trailing word at index `data_words` absorbs NO_TOKEN sentinel writes branchlessly.
    words: Vec<u32>,
}

impl TokenBitmask {
    pub fn new(vocab_size: usize) -> Self {
        let data_words = vocab_size.div_ceil(32);
        Self {
            vocab_size,
            data_words,
            words: vec![0u32; data_words + 1],
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    pub fn fill_all(&mut self) {
        for w in &mut self.words[..self.data_words] {
            *w = u32::MAX;
        }
        let rem = self.vocab_size & 31;
        if rem != 0 && self.data_words > 0 {
            self.words[self.data_words - 1] = (1u32 << rem) - 1;
        }
        self.words[self.data_words] = 0;
    }

    #[inline]
    pub fn allow_token(&mut self, token_id: u32) {
        let valid = (token_id != TrieNode::NO_TOKEN) & ((token_id as usize) < self.vocab_size);
        let keep = (valid as u32).wrapping_neg();
        let w_idx = ((token_id as usize >> 5) & (keep as usize))
            | (self.data_words & !(keep as usize));
        let b_idx = (token_id & 31) & keep;
        self.words[w_idx] |= 1u32 << b_idx;
    }

    #[inline]
    pub fn is_allowed(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return false;
        }
        (self.words[idx >> 5] >> (idx & 31)) & 1 != 0
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn words(&self) -> &[u32] {
        &self.words[..self.data_words]
    }

    pub fn count_allowed(&self) -> usize {
        self.words[..self.data_words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    pub fn first_allowed(&self) -> Option<u32> {
        for (w_idx, &word) in self.words[..self.data_words].iter().enumerate() {
            if word != 0 {
                return Some((w_idx * 32 + word.trailing_zeros() as usize) as u32);
            }
        }
        None
    }

    pub fn copy_from(&mut self, other: &Self) -> Result<(), VerifyError> {
        if self.vocab_size != other.vocab_size {
            return Err(VerifyError::TrieBuild(format!(
                "bitmask vocab mismatch: expected {}, got {}",
                self.vocab_size, other.vocab_size
            )));
        }
        self.words.copy_from_slice(&other.words);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TokTrie {
    nodes: Vec<TrieNode>,
    tokens: Vec<Vec<u8>>,
    eos_tokens: Vec<u32>,
    duplicates: HashMap<u32, Vec<u32>>,
}

struct TempTrieNode {
    byte: u8,
    token_id: u32,
    children: Vec<(u8, usize)>,
}

impl TokTrie {
    pub fn from_bytes<I, B>(tokens: I, eos_tokens: &[u32]) -> Result<Self, VerifyError>
    where
        I: IntoIterator<Item = B>,
        B: AsRef<[u8]>,
    {
        let owned: Vec<Vec<u8>> = tokens.into_iter().map(|b| b.as_ref().to_vec()).collect();
        Self::build(owned, eos_tokens.to_vec())
    }

    pub fn from_strings<I, S>(tokens: I, eos_tokens: &[u32]) -> Result<Self, VerifyError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let owned: Vec<Vec<u8>> = tokens
            .into_iter()
            .map(|s| s.as_ref().as_bytes().to_vec())
            .collect();
        Self::build(owned, eos_tokens.to_vec())
    }

    pub fn build(tokens: Vec<Vec<u8>>, mut eos_tokens: Vec<u32>) -> Result<Self, VerifyError> {
        if tokens.len() >= TrieNode::NO_TOKEN as usize {
            return Err(VerifyError::TrieBuild(format!(
                "vocab size {} exceeds 24-bit NO_TOKEN sentinel",
                tokens.len()
            )));
        }
        for &eos in &eos_tokens {
            if eos as usize >= tokens.len() {
                return Err(VerifyError::InvalidToken(eos));
            }
        }
        eos_tokens.sort_unstable();
        eos_tokens.dedup();

        let mut arena = vec![TempTrieNode {
            byte: 0,
            token_id: TrieNode::NO_TOKEN,
            children: Vec::new(),
        }];
        let mut duplicates: HashMap<u32, Vec<u32>> = HashMap::new();

        for (id_usize, bytes) in tokens.iter().enumerate() {
            let tok_id = id_usize as u32;
            if eos_tokens.binary_search(&tok_id).is_ok() || bytes.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in bytes {
                if let Some(&(_, next_idx)) = arena[cur].children.iter().find(|&&(cb, _)| cb == b) {
                    cur = next_idx;
                } else {
                    let next_idx = arena.len();
                    arena.push(TempTrieNode {
                        byte: b,
                        token_id: TrieNode::NO_TOKEN,
                        children: Vec::new(),
                    });
                    arena[cur].children.push((b, next_idx));
                    cur = next_idx;
                }
            }
            if arena[cur].token_id == TrieNode::NO_TOKEN {
                arena[cur].token_id = tok_id;
            } else {
                duplicates.entry(arena[cur].token_id).or_default().push(tok_id);
            }
        }

        for node in &mut arena {
            node.children.sort_unstable_by_key(|&(b, _)| b);
        }

        let mut nodes = Vec::with_capacity(arena.len());
        let mut stack: Vec<(usize, usize, usize)> = vec![(0, 0, 0)];
        while let Some((temp_idx, parent_out_idx, child_pos)) = stack.pop() {
            let out_idx = if child_pos == 0 {
                let idx = nodes.len();
                let parent_delta = idx.saturating_sub(parent_out_idx) as u32;
                nodes.push(TrieNode::new(
                    arena[temp_idx].byte,
                    arena[temp_idx].token_id,
                    1,
                    parent_delta,
                ));
                idx
            } else {
                parent_out_idx
            };

            if child_pos < arena[temp_idx].children.len() {
                let (_, child_temp_idx) = arena[temp_idx].children[child_pos];
                stack.push((temp_idx, out_idx, child_pos + 1));
                stack.push((child_temp_idx, out_idx, 0));
            } else {
                let subtree = nodes.len() - out_idx;
                if subtree > TrieNode::SUBTREE_MAX {
                    return Err(VerifyError::TrieBuild(format!(
                        "trie subtree size {subtree} exceeds 22-bit capacity"
                    )));
                }
                let p_delta = nodes[out_idx].parent_delta() as u32;
                nodes[out_idx] = TrieNode::new(
                    nodes[out_idx].byte(),
                    nodes[out_idx].token_id(),
                    subtree as u32,
                    p_delta,
                );
            }
        }

        Ok(Self {
            nodes,
            tokens,
            eos_tokens,
            duplicates,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn nodes(&self) -> &[TrieNode] {
        &self.nodes
    }

    #[inline]
    pub fn token_bytes(&self, tok: u32) -> Result<&[u8], VerifyError> {
        self.tokens
            .get(tok as usize)
            .map(Vec::as_slice)
            .ok_or(VerifyError::InvalidToken(tok))
    }

    #[inline]
    pub fn is_eos(&self, tok: u32) -> bool {
        self.eos_tokens.binary_search(&tok).is_ok()
    }

    #[inline]
    pub fn eos_tokens(&self) -> &[u32] {
        &self.eos_tokens
    }

    #[inline]
    fn allow_node_tokens(&self, tok: u32, out: &mut TokenBitmask) {
        out.allow_token(tok);
        if tok != TrieNode::NO_TOKEN
            && !self.duplicates.is_empty()
            && let Some(dups) = self.duplicates.get(&tok)
        {
            for &dup in dups {
                out.allow_token(dup);
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum MaskResult<'a> {
    AllAllowed,
    ForcedTokens(&'a [u32]),
    Bitmask(&'a [u32]),
    Terminated,
}

pub trait LockstepAutomaton {
    fn snapshot(&self) -> StateId;
    fn rollback_to(&mut self, state: StateId) -> Result<(), VerifyError>;
    fn compute_mask_into(&mut self, out: &mut TokenBitmask) -> Result<MaskResult<'_>, VerifyError>;
    fn try_accept_token(&mut self, tok: u32) -> Result<bool, VerifyError>;
    fn verify_draft_block(
        &mut self,
        draft: &[u32],
        mask_rows: &mut [TokenBitmask],
    ) -> Result<usize, VerifyError>;
    fn is_accepting(&self) -> bool;
}

#[derive(Clone, Debug)]
struct BiasCache {
    valid: bool,
    kind: CachedMaskKind,
    bitmask: TokenBitmask,
    forced_tokens: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CachedMaskKind {
    AllAllowed,
    ForcedTokens,
    Bitmask,
    Terminated,
}

impl BiasCache {
    fn new(vocab_size: usize) -> Self {
        Self {
            valid: false,
            kind: CachedMaskKind::Bitmask,
            bitmask: TokenBitmask::new(vocab_size),
            forced_tokens: Vec::new(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.valid = false;
        self.forced_tokens.clear();
    }

    fn as_result(&self) -> MaskResult<'_> {
        match self.kind {
            CachedMaskKind::AllAllowed => MaskResult::AllAllowed,
            CachedMaskKind::ForcedTokens => MaskResult::ForcedTokens(&self.forced_tokens),
            CachedMaskKind::Bitmask => MaskResult::Bitmask(self.bitmask.words()),
            CachedMaskKind::Terminated => MaskResult::Terminated,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JsonSchemaOptions {
    pub allow_whitespace: bool,
}

impl Default for JsonSchemaOptions {
    fn default() -> Self {
        Self {
            allow_whitespace: true,
        }
    }
}

#[derive(Clone, Debug)]
enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String,
    Enum {
        candidates: Vec<Vec<u8>>,
    },
    Array {
        items: usize,
        min_items: Option<u32>,
        max_items: Option<u32>,
    },
    Object {
        props: Vec<PropSpec>,
        required_mask: u128,
        additional: AdditionalProps,
        unsatisfiable: bool,
    },
    Union {
        variants: Vec<usize>,
    },
}

#[derive(Clone, Debug)]
struct PropSpec {
    name: String,
    quoted_bytes: Vec<u8>,
    schema: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdditionalProps {
    Forbid,
    AllowAny,
    Schema(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StringPhase {
    Body,
    Escape,
    Unicode { rem: u8, acc: u16 },
    ExpectSurrogateSlash,
    ExpectSurrogateU,
    ExpectLowSurrogate { rem: u8, acc: u16 },
    Utf8 { rem: u8, lo: u8, hi: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    Zero,
    IntDigits,
    Dot,
    FracDigits,
    ExpSign,
    ExpFirst,
    ExpDigits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrayPhase {
    ExpectLBracket,
    AfterLBracket,
    AfterValue,
    ExpectItem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjectPhase {
    ExpectLBrace,
    AfterLBrace,
    AfterValue,
    ExpectKey,
    ReadingKnownKey { pos: u16, lo: u16, hi: u16 },
    ReadingAnyKey { phase: StringPhase, key_start: u32 },
    ExpectColon { val_schema: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frame {
    ValueStart { schema: usize },
    TrailingWs,
    Null { pos: u8 },
    Bool { is_true: bool, pos: u8 },
    String(StringPhase),
    Number { integer_only: bool, phase: NumPhase },
    Enum { schema: usize, byte_pos: u16, lo: u16, hi: u16 },
    Array { schema: usize, phase: ArrayPhase, count: u32 },
    Object { schema: usize, phase: ObjectPhase, seen_mask: u128 },
}

#[derive(Clone, Copy, Debug)]
enum UndoOp {
    Pop,
    Push(Frame),
    ReplaceTop(Frame),
}

#[derive(Clone, Copy, Debug)]
struct JsonCheckpoint {
    byte_depth: u32,
    frames_start: usize,
    frames_len: usize,
    undo_marks_len: usize,
    undo_ops_len: usize,
    terminated: bool,
}

const ANY_SCHEMA_SENTINEL: usize = usize::MAX;
const MAX_FORCED_RUN_BYTES: usize = 128;
const MAX_FORCED_TOKENS: usize = 64;

pub struct JsonSchemaAutomaton {
    trie: Arc<TokTrie>,
    schemas: Vec<SchemaNode>,
    options: JsonSchemaOptions,
    frames: Vec<Frame>,
    accepted_bytes: Vec<u8>,
    undo_marks: Vec<usize>,
    undo_ops: Vec<UndoOp>,
    checkpoints: Vec<JsonCheckpoint>,
    checkpoint_frames: Vec<Frame>,
    token_depth: u32,
    terminated: bool,
    bias_cache: BiasCache,
}

impl JsonSchemaAutomaton {
    pub fn new(schema_json: &str, trie: Arc<TokTrie>) -> Result<Self, VerifyError> {
        Self::with_options(schema_json, trie, JsonSchemaOptions::default())
    }

    pub fn with_options(
        schema_json: &str,
        trie: Arc<TokTrie>,
        options: JsonSchemaOptions,
    ) -> Result<Self, VerifyError> {
        let root_val: Value = serde_json::from_str(schema_json)
            .map_err(|e| VerifyError::InvalidSchema(e.to_string()))?;
        let mut schemas = Vec::new();
        let mut refs = HashMap::new();
        let root_id = compile_schema_node(&root_val, &root_val, &mut schemas, &mut refs, 0)?;

        let init_frames = vec![Frame::ValueStart { schema: root_id }];
        let checkpoints = vec![JsonCheckpoint {
            byte_depth: 0,
            frames_start: 0,
            frames_len: init_frames.len(),
            undo_marks_len: 0,
            undo_ops_len: 0,
            terminated: false,
        }];
        let checkpoint_frames = init_frames.clone();
        let vocab_size = trie.vocab_size();

        Ok(Self {
            trie,
            schemas,
            options,
            frames: init_frames,
            accepted_bytes: Vec::with_capacity(256),
            undo_marks: Vec::with_capacity(256),
            undo_ops: Vec::with_capacity(512),
            checkpoints,
            checkpoint_frames,
            token_depth: 0,
            terminated: false,
            bias_cache: BiasCache::new(vocab_size),
        })
    }

    pub fn accepted_bytes(&self) -> &[u8] {
        &self.accepted_bytes
    }

    #[inline]
    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\n' | b'\r')
    }

    fn rollback_to_byte(&mut self, target_byte_depth: usize) {
        while self.undo_marks.len() > target_byte_depth {
            let mark = self.undo_marks.pop().unwrap_or(0);
            while self.undo_ops.len() > mark {
                match self.undo_ops.pop() {
                    Some(UndoOp::Pop) => {
                        self.frames.pop();
                    }
                    Some(UndoOp::Push(f)) => {
                        self.frames.push(f);
                    }
                    Some(UndoOp::ReplaceTop(f)) => {
                        if let Some(top) = self.frames.last_mut() {
                            *top = f;
                        }
                    }
                    None => break,
                }
            }
            self.accepted_bytes.pop();
        }
    }

    fn rollback_state_only(&mut self, state: StateId) -> Result<(), VerifyError> {
        let cur = self.snapshot();
        let idx = state.token_depth as usize;
        let Some(&ckpt) = self.checkpoints.get(idx) else {
            return Err(VerifyError::InvalidRollback {
                current: cur,
                target: state,
            });
        };
        if ckpt.byte_depth != state.byte_depth {
            return Err(VerifyError::InvalidRollback {
                current: cur,
                target: state,
            });
        }
        self.frames.clear();
        self.frames.extend_from_slice(
            &self.checkpoint_frames[ckpt.frames_start..ckpt.frames_start + ckpt.frames_len],
        );
        self.checkpoints.truncate(idx + 1);
        self.checkpoint_frames
            .truncate(ckpt.frames_start + ckpt.frames_len);
        self.accepted_bytes.truncate(ckpt.byte_depth as usize);
        self.undo_marks.truncate(ckpt.undo_marks_len);
        self.undo_ops.truncate(ckpt.undo_ops_len);
        self.token_depth = state.token_depth;
        self.terminated = ckpt.terminated;
        Ok(())
    }

    fn replace_top(&mut self, next: Frame) {
        if let Some(&prev) = self.frames.last() {
            self.undo_ops.push(UndoOp::ReplaceTop(prev));
            if let Some(top) = self.frames.last_mut() {
                *top = next;
            }
        }
    }

    fn push_frame(&mut self, next: Frame) {
        self.undo_ops.push(UndoOp::Pop);
        self.frames.push(next);
    }

    fn pop_frame(&mut self) {
        if let Some(prev) = self.frames.pop() {
            self.undo_ops.push(UndoOp::Push(prev));
            if self.frames.is_empty() {
                self.push_frame(Frame::TrailingWs);
            }
        }
    }

    fn can_start_schema(&self, schema: usize, b: u8) -> bool {
        if schema == ANY_SCHEMA_SENTINEL {
            return matches!(
                b,
                b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
            );
        }
        match &self.schemas[schema] {
            SchemaNode::Any => matches!(
                b,
                b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
            ),
            SchemaNode::Null => b == b'n',
            SchemaNode::Bool => b == b't' || b == b'f',
            SchemaNode::Integer | SchemaNode::Number => b == b'-' || b.is_ascii_digit(),
            SchemaNode::String => b == b'"',
            SchemaNode::Enum { candidates } => {
                !candidates.is_empty() && candidates.iter().any(|c| c.first() == Some(&b))
            }
            SchemaNode::Array { .. } => b == b'[',
            SchemaNode::Object { unsatisfiable, .. } => !unsatisfiable && b == b'{',
            SchemaNode::Union { variants } => variants.iter().any(|&v| self.can_start_schema(v, b)),
        }
    }

    fn pick_union_variant(&self, variants: &[usize], b: u8) -> Option<usize> {
        let mut matched: Option<usize> = None;
        for &v in variants {
            if self.can_start_schema(v, b) {
                matched = match matched {
                    None => Some(v),
                    Some(prev) => match (&self.schemas[prev], &self.schemas[v]) {
                        (SchemaNode::Integer, SchemaNode::Number) => Some(v),
                        (SchemaNode::Number, SchemaNode::Integer) => Some(prev),
                        (SchemaNode::Enum { .. }, SchemaNode::String) if b == b'"' => Some(v),
                        (SchemaNode::String, SchemaNode::Enum { .. }) if b == b'"' => Some(prev),
                        _ => Some(prev),
                    },
                };
            }
        }
        matched
    }

    fn step_string_phase(phase: StringPhase, b: u8) -> Option<Option<StringPhase>> {
        match phase {
            StringPhase::Body => match b {
                b'"' => Some(None),
                b'\\' => Some(Some(StringPhase::Escape)),
                0x00..=0x1f => None,
                0x20..=0x7f => Some(Some(StringPhase::Body)),
                0xc2..=0xdf => Some(Some(StringPhase::Utf8 {
                    rem: 1,
                    lo: 0x80,
                    hi: 0xbf,
                })),
                0xe0 => Some(Some(StringPhase::Utf8 {
                    rem: 2,
                    lo: 0xa0,
                    hi: 0xbf,
                })),
                0xe1..=0xec | 0xee..=0xef => Some(Some(StringPhase::Utf8 {
                    rem: 2,
                    lo: 0x80,
                    hi: 0xbf,
                })),
                0xed => Some(Some(StringPhase::Utf8 {
                    rem: 2,
                    lo: 0x80,
                    hi: 0x9f,
                })),
                0xf0 => Some(Some(StringPhase::Utf8 {
                    rem: 3,
                    lo: 0x90,
                    hi: 0xbf,
                })),
                0xf1..=0xf3 => Some(Some(StringPhase::Utf8 {
                    rem: 3,
                    lo: 0x80,
                    hi: 0xbf,
                })),
                0xf4 => Some(Some(StringPhase::Utf8 {
                    rem: 3,
                    lo: 0x80,
                    hi: 0x8f,
                })),
                _ => None,
            },
            StringPhase::Utf8 { rem, lo, hi } => {
                if !(lo..=hi).contains(&b) {
                    return None;
                }
                if rem == 1 {
                    Some(Some(StringPhase::Body))
                } else {
                    Some(Some(StringPhase::Utf8 {
                        rem: rem - 1,
                        lo: 0x80,
                        hi: 0xbf,
                    }))
                }
            }
            StringPhase::Escape => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    Some(Some(StringPhase::Body))
                }
                b'u' => Some(Some(StringPhase::Unicode { rem: 4, acc: 0 })),
                _ => None,
            },
            StringPhase::Unicode { rem, acc } => {
                let nib = hex_nibble(b)?;
                let next_acc = (acc << 4) | nib;
                if rem > 1 {
                    Some(Some(StringPhase::Unicode {
                        rem: rem - 1,
                        acc: next_acc,
                    }))
                } else if (0xd800..=0xdbff).contains(&next_acc) {
                    Some(Some(StringPhase::ExpectSurrogateSlash))
                } else if (0xdc00..=0xdfff).contains(&next_acc) {
                    None
                } else {
                    Some(Some(StringPhase::Body))
                }
            }
            StringPhase::ExpectSurrogateSlash => {
                if b == b'\\' {
                    Some(Some(StringPhase::ExpectSurrogateU))
                } else {
                    None
                }
            }
            StringPhase::ExpectSurrogateU => {
                if b == b'u' {
                    Some(Some(StringPhase::ExpectLowSurrogate { rem: 4, acc: 0 }))
                } else {
                    None
                }
            }
            StringPhase::ExpectLowSurrogate { rem, acc } => {
                let nib = hex_nibble(b)?;
                let next_acc = (acc << 4) | nib;
                if rem > 1 {
                    Some(Some(StringPhase::ExpectLowSurrogate {
                        rem: rem - 1,
                        acc: next_acc,
                    }))
                } else if (0xdc00..=0xdfff).contains(&next_acc) {
                    Some(Some(StringPhase::Body))
                } else {
                    None
                }
            }
        }
    }

    fn step_byte(&mut self, b: u8) -> bool {
        let mark = self.undo_ops.len();
        self.undo_marks.push(mark);
        self.accepted_bytes.push(b);

        if self.step_byte_inner(b) {
            true
        } else {
            let target = self.undo_marks.len() - 1;
            self.rollback_to_byte(target);
            false
        }
    }

    fn step_byte_inner(&mut self, b: u8) -> bool {
        for _ in 0..4 {
            let Some(&top) = self.frames.last() else {
                return false;
            };
            match top {
                Frame::TrailingWs => {
                    return self.options.allow_whitespace && Self::is_ws(b);
                }
                Frame::ValueStart { schema } => {
                    if self.options.allow_whitespace && Self::is_ws(b) {
                        return true;
                    }
                    let node = if schema == ANY_SCHEMA_SENTINEL {
                        &SchemaNode::Any
                    } else {
                        &self.schemas[schema]
                    };
                    let concrete = match node {
                        SchemaNode::Any => match b {
                            b'{' => Frame::Object {
                                schema: ANY_SCHEMA_SENTINEL,
                                phase: ObjectPhase::ExpectLBrace,
                                seen_mask: 0,
                            },
                            b'[' => Frame::Array {
                                schema: ANY_SCHEMA_SENTINEL,
                                phase: ArrayPhase::ExpectLBracket,
                                count: 0,
                            },
                            b'"' => {
                                self.replace_top(Frame::String(StringPhase::Body));
                                return true;
                            }
                            b't' => {
                                self.replace_top(Frame::Bool {
                                    is_true: true,
                                    pos: 1,
                                });
                                return true;
                            }
                            b'f' => {
                                self.replace_top(Frame::Bool {
                                    is_true: false,
                                    pos: 1,
                                });
                                return true;
                            }
                            b'n' => {
                                self.replace_top(Frame::Null { pos: 1 });
                                return true;
                            }
                            b'-' => {
                                self.replace_top(Frame::Number {
                                    integer_only: false,
                                    phase: NumPhase::AfterMinus,
                                });
                                return true;
                            }
                            b'0' => {
                                self.replace_top(Frame::Number {
                                    integer_only: false,
                                    phase: NumPhase::Zero,
                                });
                                return true;
                            }
                            b'1'..=b'9' => {
                                self.replace_top(Frame::Number {
                                    integer_only: false,
                                    phase: NumPhase::IntDigits,
                                });
                                return true;
                            }
                            _ => return false,
                        },
                        SchemaNode::Null => {
                            if b != b'n' {
                                return false;
                            }
                            self.replace_top(Frame::Null { pos: 1 });
                            return true;
                        }
                        SchemaNode::Bool => match b {
                            b't' => {
                                self.replace_top(Frame::Bool {
                                    is_true: true,
                                    pos: 1,
                                });
                                return true;
                            }
                            b'f' => {
                                self.replace_top(Frame::Bool {
                                    is_true: false,
                                    pos: 1,
                                });
                                return true;
                            }
                            _ => return false,
                        },
                        SchemaNode::Integer => match b {
                            b'-' => {
                                self.replace_top(Frame::Number {
                                    integer_only: true,
                                    phase: NumPhase::AfterMinus,
                                });
                                return true;
                            }
                            b'0' => {
                                self.replace_top(Frame::Number {
                                    integer_only: true,
                                    phase: NumPhase::Zero,
                                });
                                return true;
                            }
                            b'1'..=b'9' => {
                                self.replace_top(Frame::Number {
                                    integer_only: true,
                                    phase: NumPhase::IntDigits,
                                });
                                return true;
                            }
                            _ => return false,
                        },
                        SchemaNode::Number => match b {
                            b'-' => {
                                self.replace_top(Frame::Number {
                                    integer_only: false,
                                    phase: NumPhase::AfterMinus,
                                });
                                return true;
                            }
                            b'0' => {
                                self.replace_top(Frame::Number {
                                    integer_only: false,
                                    phase: NumPhase::Zero,
                                });
                                return true;
                            }
                            b'1'..=b'9' => {
                                self.replace_top(Frame::Number {
                                    integer_only: false,
                                    phase: NumPhase::IntDigits,
                                });
                                return true;
                            }
                            _ => return false,
                        },
                        SchemaNode::String => {
                            if b != b'"' {
                                return false;
                            }
                            self.replace_top(Frame::String(StringPhase::Body));
                            return true;
                        }
                        SchemaNode::Enum { candidates } => {
                            if candidates.is_empty() {
                                return false;
                            }
                            Frame::Enum {
                                schema,
                                byte_pos: 0,
                                lo: 0,
                                hi: candidates.len() as u16,
                            }
                        }
                        SchemaNode::Array { .. } => Frame::Array {
                            schema,
                            phase: ArrayPhase::ExpectLBracket,
                            count: 0,
                        },
                        SchemaNode::Object { unsatisfiable, .. } => {
                            if *unsatisfiable {
                                return false;
                            }
                            Frame::Object {
                                schema,
                                phase: ObjectPhase::ExpectLBrace,
                                seen_mask: 0,
                            }
                        }
                        SchemaNode::Union { variants } => {
                            let Some(chosen) = self.pick_union_variant(variants, b) else {
                                return false;
                            };
                            self.replace_top(Frame::ValueStart { schema: chosen });
                            continue;
                        }
                    };
                    self.replace_top(concrete);
                }
                Frame::Null { pos } => {
                    if b != b"null"[pos as usize] {
                        return false;
                    }
                    if pos == 3 {
                        self.pop_frame();
                    } else {
                        self.replace_top(Frame::Null { pos: pos + 1 });
                    }
                    return true;
                }
                Frame::Bool { is_true, pos } => {
                    let lit: &[u8] = if is_true { b"true" } else { b"false" };
                    if b != lit[pos as usize] {
                        return false;
                    }
                    if (pos as usize) + 1 == lit.len() {
                        self.pop_frame();
                    } else {
                        self.replace_top(Frame::Bool {
                            is_true,
                            pos: pos + 1,
                        });
                    }
                    return true;
                }
                Frame::String(phase) => match Self::step_string_phase(phase, b) {
                    Some(None) => {
                        self.pop_frame();
                        return true;
                    }
                    Some(Some(next_phase)) => {
                        self.replace_top(Frame::String(next_phase));
                        return true;
                    }
                    None => return false,
                },
                Frame::Number {
                    integer_only,
                    phase,
                } => {
                    let next_phase = match phase {
                        NumPhase::AfterMinus => match b {
                            b'0' => Some(NumPhase::Zero),
                            b'1'..=b'9' => Some(NumPhase::IntDigits),
                            _ => return false,
                        },
                        NumPhase::Zero => match b {
                            b'.' if !integer_only => Some(NumPhase::Dot),
                            b'e' | b'E' if !integer_only => Some(NumPhase::ExpSign),
                            b'0'..=b'9' => return false,
                            _ => None,
                        },
                        NumPhase::IntDigits => match b {
                            b'0'..=b'9' => Some(NumPhase::IntDigits),
                            b'.' if !integer_only => Some(NumPhase::Dot),
                            b'e' | b'E' if !integer_only => Some(NumPhase::ExpSign),
                            _ => None,
                        },
                        NumPhase::Dot => match b {
                            b'0'..=b'9' => Some(NumPhase::FracDigits),
                            _ => return false,
                        },
                        NumPhase::FracDigits => match b {
                            b'0'..=b'9' => Some(NumPhase::FracDigits),
                            b'e' | b'E' => Some(NumPhase::ExpSign),
                            _ => None,
                        },
                        NumPhase::ExpSign => match b {
                            b'+' | b'-' => Some(NumPhase::ExpFirst),
                            b'0'..=b'9' => Some(NumPhase::ExpDigits),
                            _ => return false,
                        },
                        NumPhase::ExpFirst => match b {
                            b'0'..=b'9' => Some(NumPhase::ExpDigits),
                            _ => return false,
                        },
                        NumPhase::ExpDigits => match b {
                            b'0'..=b'9' => Some(NumPhase::ExpDigits),
                            _ => None,
                        },
                    };
                    if let Some(np) = next_phase {
                        self.replace_top(Frame::Number {
                            integer_only,
                            phase: np,
                        });
                        return true;
                    }
                    self.pop_frame();
                }
                Frame::Enum {
                    schema,
                    byte_pos,
                    lo,
                    hi,
                } => {
                    let pos = byte_pos as usize;
                    let SchemaNode::Enum { candidates } = &self.schemas[schema] else {
                        return false;
                    };
                    let mut nlo = None;
                    let mut nhi = 0usize;
                    for (idx, cand) in candidates
                        .iter()
                        .enumerate()
                        .take(hi as usize)
                        .skip(lo as usize)
                    {
                        if cand.get(pos) == Some(&b) {
                            if nlo.is_none() {
                                nlo = Some(idx);
                            }
                            nhi = idx + 1;
                        }
                    }
                    if let Some(l) = nlo {
                        let exact_done = l + 1 == nhi && candidates[l].len() == pos + 1;
                        if exact_done {
                            self.pop_frame();
                        } else {
                            self.replace_top(Frame::Enum {
                                schema,
                                byte_pos: byte_pos + 1,
                                lo: l as u16,
                                hi: nhi as u16,
                            });
                        }
                        return true;
                    }
                    if candidates[lo as usize].len() == pos {
                        self.pop_frame();
                    } else {
                        return false;
                    }
                }
                Frame::Array {
                    schema,
                    phase,
                    count,
                } => {
                    if self.options.allow_whitespace && Self::is_ws(b) {
                        return true;
                    }
                    let (items_schema, min_items, max_items) = if schema == ANY_SCHEMA_SENTINEL {
                        (ANY_SCHEMA_SENTINEL, None, None)
                    } else if let SchemaNode::Array {
                        items,
                        min_items,
                        max_items,
                    } = self.schemas[schema]
                    {
                        (items, min_items, max_items)
                    } else {
                        return false;
                    };

                    match phase {
                        ArrayPhase::ExpectLBracket => {
                            if b != b'[' {
                                return false;
                            }
                            self.replace_top(Frame::Array {
                                schema,
                                phase: ArrayPhase::AfterLBracket,
                                count: 0,
                            });
                            return true;
                        }
                        ArrayPhase::AfterLBracket => {
                            if b == b']' {
                                if min_items.is_some_and(|m| m > 0) {
                                    return false;
                                }
                                self.pop_frame();
                                return true;
                            }
                            if max_items.is_some_and(|m| count >= m) {
                                return false;
                            }
                            self.replace_top(Frame::Array {
                                schema,
                                phase: ArrayPhase::AfterValue,
                                count: count + 1,
                            });
                            self.push_frame(Frame::ValueStart {
                                schema: items_schema,
                            });
                        }
                        ArrayPhase::AfterValue => match b {
                            b',' => {
                                if max_items.is_some_and(|m| count >= m) {
                                    return false;
                                }
                                self.replace_top(Frame::Array {
                                    schema,
                                    phase: ArrayPhase::ExpectItem,
                                    count,
                                });
                                return true;
                            }
                            b']' => {
                                if min_items.is_some_and(|m| count < m) {
                                    return false;
                                }
                                self.pop_frame();
                                return true;
                            }
                            _ => return false,
                        },
                        ArrayPhase::ExpectItem => {
                            if max_items.is_some_and(|m| count >= m) {
                                return false;
                            }
                            self.replace_top(Frame::Array {
                                schema,
                                phase: ArrayPhase::AfterValue,
                                count: count + 1,
                            });
                            self.push_frame(Frame::ValueStart {
                                schema: items_schema,
                            });
                        }
                    }
                }
                Frame::Object {
                    schema,
                    phase,
                    seen_mask,
                } => {
                    match phase {
                        ObjectPhase::ReadingKnownKey { pos, lo, hi } => {
                            let SchemaNode::Object { props, .. } = &self.schemas[schema] else {
                                return false;
                            };
                            let p = pos as usize;
                            let mut new_lo = None;
                            let mut new_hi = 0usize;
                            let mut any_unseen = false;
                            let mut finished_prop = None;
                            for (idx, prop) in props
                                .iter()
                                .enumerate()
                                .take(hi as usize)
                                .skip(lo as usize)
                            {
                                if prop.quoted_bytes.get(p) == Some(&b) {
                                    if new_lo.is_none() {
                                        new_lo = Some(idx);
                                    }
                                    new_hi = idx + 1;
                                    if (seen_mask & (1u128 << idx)) == 0 {
                                        any_unseen = true;
                                        if b == b'"' && prop.quoted_bytes.len() == p + 1 {
                                            finished_prop = Some(idx);
                                        }
                                    }
                                }
                            }
                            if !any_unseen {
                                return false;
                            }
                            if let Some(prop_idx) = finished_prop {
                                let val_schema = props[prop_idx].schema;
                                self.replace_top(Frame::Object {
                                    schema,
                                    phase: ObjectPhase::ExpectColon { val_schema },
                                    seen_mask: seen_mask | (1u128 << prop_idx),
                                });
                            } else if let Some(nl) = new_lo {
                                self.replace_top(Frame::Object {
                                    schema,
                                    phase: ObjectPhase::ReadingKnownKey {
                                        pos: pos + 1,
                                        lo: nl as u16,
                                        hi: new_hi as u16,
                                    },
                                    seen_mask,
                                });
                            }
                            return true;
                        }
                        ObjectPhase::ReadingAnyKey {
                            phase: str_phase,
                            key_start,
                        } => match Self::step_string_phase(str_phase, b) {
                            Some(None) => {
                                let key_slice = &self.accepted_bytes[key_start as usize..];
                                let Ok(decoded_key) = serde_json::from_slice::<String>(key_slice)
                                else {
                                    return false;
                                };
                                let (val_schema, next_seen) = if schema == ANY_SCHEMA_SENTINEL {
                                    (ANY_SCHEMA_SENTINEL, seen_mask)
                                } else {
                                    let SchemaNode::Object {
                                        props, additional, ..
                                    } = &self.schemas[schema]
                                    else {
                                        return false;
                                    };
                                    if let Some(idx) =
                                        props.iter().position(|p| p.name == decoded_key)
                                    {
                                        (props[idx].schema, seen_mask | (1u128 << idx))
                                    } else {
                                        let add_schema = match *additional {
                                            AdditionalProps::Forbid => return false,
                                            AdditionalProps::AllowAny => ANY_SCHEMA_SENTINEL,
                                            AdditionalProps::Schema(s) => s,
                                        };
                                        (add_schema, seen_mask)
                                    }
                                };
                                self.replace_top(Frame::Object {
                                    schema,
                                    phase: ObjectPhase::ExpectColon { val_schema },
                                    seen_mask: next_seen,
                                });
                                return true;
                            }
                            Some(Some(next_str_phase)) => {
                                self.replace_top(Frame::Object {
                                    schema,
                                    phase: ObjectPhase::ReadingAnyKey {
                                        phase: next_str_phase,
                                        key_start,
                                    },
                                    seen_mask,
                                });
                                return true;
                            }
                            None => return false,
                        },
                        _ => {}
                    }

                    if self.options.allow_whitespace && Self::is_ws(b) {
                        return true;
                    }

                    let (prop_count, req_mask, additional) = if schema == ANY_SCHEMA_SENTINEL {
                        (0usize, 0u128, AdditionalProps::AllowAny)
                    } else if let SchemaNode::Object {
                        props,
                        required_mask,
                        additional,
                        ..
                    } = &self.schemas[schema]
                    {
                        (props.len(), *required_mask, *additional)
                    } else {
                        return false;
                    };

                    let all_props_mask = if prop_count == 128 {
                        u128::MAX
                    } else {
                        (1u128 << prop_count) - 1
                    };
                    let has_unseen_prop = (seen_mask & all_props_mask) != all_props_mask;
                    let can_add_key = additional != AdditionalProps::Forbid || has_unseen_prop;
                    let req_satisfied = (seen_mask & req_mask) == req_mask;

                    match phase {
                        ObjectPhase::ExpectLBrace => {
                            if b != b'{' {
                                return false;
                            }
                            self.replace_top(Frame::Object {
                                schema,
                                phase: ObjectPhase::AfterLBrace,
                                seen_mask: 0,
                            });
                            return true;
                        }
                        ObjectPhase::AfterLBrace | ObjectPhase::ExpectKey => {
                            if phase == ObjectPhase::AfterLBrace && b == b'}' {
                                if !req_satisfied {
                                    return false;
                                }
                                self.pop_frame();
                                return true;
                            }
                            if b != b'"' || !can_add_key {
                                return false;
                            }
                            if additional == AdditionalProps::Forbid {
                                self.replace_top(Frame::Object {
                                    schema,
                                    phase: ObjectPhase::ReadingKnownKey {
                                        pos: 1,
                                        lo: 0,
                                        hi: prop_count as u16,
                                    },
                                    seen_mask,
                                });
                            } else {
                                let key_start = (self.accepted_bytes.len() - 1) as u32;
                                self.replace_top(Frame::Object {
                                    schema,
                                    phase: ObjectPhase::ReadingAnyKey {
                                        phase: StringPhase::Body,
                                        key_start,
                                    },
                                    seen_mask,
                                });
                            }
                            return true;
                        }
                        ObjectPhase::AfterValue => match b {
                            b',' => {
                                if !can_add_key {
                                    return false;
                                }
                                self.replace_top(Frame::Object {
                                    schema,
                                    phase: ObjectPhase::ExpectKey,
                                    seen_mask,
                                });
                                return true;
                            }
                            b'}' => {
                                if !req_satisfied {
                                    return false;
                                }
                                self.pop_frame();
                                return true;
                            }
                            _ => return false,
                        },
                        ObjectPhase::ExpectColon { val_schema } => {
                            if b != b':' {
                                return false;
                            }
                            self.replace_top(Frame::Object {
                                schema,
                                phase: ObjectPhase::AfterValue,
                                seen_mask,
                            });
                            self.push_frame(Frame::ValueStart { schema: val_schema });
                            return true;
                        }
                        ObjectPhase::ReadingKnownKey { .. }
                        | ObjectPhase::ReadingAnyKey { .. } => unreachable!(),
                    }
                }
            }
        }
        false
    }

    pub fn forced_literal_bytes(&mut self) -> Vec<u8> {
        let saved_depth = self.accepted_bytes.len();
        let mut forced = Vec::new();
        for _ in 0..MAX_FORCED_RUN_BYTES {
            if self.is_accepting() || self.terminated {
                break;
            }
            let mut single: Option<u8> = None;
            let mut multiple = false;
            for b in 0u8..=255 {
                let d = self.accepted_bytes.len();
                if self.step_byte(b) {
                    self.rollback_to_byte(d);
                    if single.is_some() {
                        multiple = true;
                        break;
                    }
                    single = Some(b);
                }
            }
            if multiple {
                break;
            }
            if let Some(only_b) = single {
                if self.step_byte(only_b) {
                    forced.push(only_b);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        self.rollback_to_byte(saved_depth);
        forced
    }

    fn fill_bitmask_raw(&mut self, out: &mut TokenBitmask) {
        out.clear();
        if self.terminated {
            return;
        }
        if self.is_accepting() {
            for &eos in self.trie.eos_tokens() {
                out.allow_token(eos);
            }
        }

        let forced_bytes = self.forced_literal_bytes();
        let trie = Arc::clone(&self.trie);
        let nodes = trie.nodes();
        let total = nodes.len();
        let base_depth = self.accepted_bytes.len();
        let mut branch_ends: Vec<(usize, usize)> = Vec::with_capacity(64);
        let mut idx = 1usize;

        while idx < total {
            while let Some(&(end_idx, saved_depth)) = branch_ends.last() {
                if idx >= end_idx {
                    branch_ends.pop();
                    self.rollback_to_byte(saved_depth);
                } else {
                    break;
                }
            }
            let node = nodes[idx];
            let byte = node.byte();
            let subtree_end = idx + node.subtree_size();
            let cur_depth = self.accepted_bytes.len();
            let rel_depth = cur_depth - base_depth;
            let forced_match = rel_depth >= forced_bytes.len() || byte == forced_bytes[rel_depth];

            if forced_match && self.step_byte(byte) {
                trie.allow_node_tokens(node.token_id(), out);
                if idx + 1 < subtree_end {
                    branch_ends.push((subtree_end, cur_depth));
                    idx += 1;
                } else {
                    self.rollback_to_byte(cur_depth);
                    idx = subtree_end;
                }
            } else {
                idx = subtree_end;
            }
        }
        while let Some((_, saved_depth)) = branch_ends.pop() {
            self.rollback_to_byte(saved_depth);
        }
    }

    fn accept_token_no_cache_clear(&mut self, tok: u32) -> Result<bool, VerifyError> {
        if tok as usize >= self.trie.vocab_size() {
            return Err(VerifyError::InvalidToken(tok));
        }
        if self.terminated {
            return Ok(false);
        }
        if self.trie.is_eos(tok) {
            if !self.is_accepting() {
                return Ok(false);
            }
            self.terminated = true;
            self.token_depth += 1;
            let cur_frames_start = self.checkpoint_frames.len();
            self.checkpoint_frames.extend_from_slice(&self.frames);
            self.checkpoints.push(JsonCheckpoint {
                byte_depth: self.accepted_bytes.len() as u32,
                frames_start: cur_frames_start,
                frames_len: self.frames.len(),
                undo_marks_len: self.undo_marks.len(),
                undo_ops_len: self.undo_ops.len(),
                terminated: true,
            });
            return Ok(true);
        }

        let trie = Arc::clone(&self.trie);
        let bytes = trie.token_bytes(tok)?;
        let saved_depth = self.accepted_bytes.len();
        for &b in bytes {
            if !self.step_byte(b) {
                self.rollback_to_byte(saved_depth);
                return Ok(false);
            }
        }

        self.token_depth += 1;
        let frames_start = self.checkpoint_frames.len();
        self.checkpoint_frames.extend_from_slice(&self.frames);
        self.checkpoints.push(JsonCheckpoint {
            byte_depth: self.accepted_bytes.len() as u32,
            frames_start,
            frames_len: self.frames.len(),
            undo_marks_len: self.undo_marks.len(),
            undo_ops_len: self.undo_ops.len(),
            terminated: false,
        });
        Ok(true)
    }
}

impl LockstepAutomaton for JsonSchemaAutomaton {
    fn snapshot(&self) -> StateId {
        StateId {
            token_depth: self.token_depth,
            byte_depth: self.accepted_bytes.len() as u32,
        }
    }

    fn rollback_to(&mut self, state: StateId) -> Result<(), VerifyError> {
        self.rollback_state_only(state)?;
        self.bias_cache.clear();
        Ok(())
    }

    fn compute_mask_into(&mut self, out: &mut TokenBitmask) -> Result<MaskResult<'_>, VerifyError> {
        if out.vocab_size() != self.trie.vocab_size() {
            return Err(VerifyError::TrieBuild(format!(
                "bitmask vocab mismatch: expected {}, got {}",
                self.trie.vocab_size(),
                out.vocab_size()
            )));
        }
        if self.bias_cache.valid {
            out.copy_from(&self.bias_cache.bitmask)?;
            return Ok(self.bias_cache.as_result());
        }
        if self.terminated {
            out.clear();
            self.bias_cache.bitmask.clear();
            self.bias_cache.kind = CachedMaskKind::Terminated;
            self.bias_cache.valid = true;
            return Ok(MaskResult::Terminated);
        }

        self.fill_bitmask_raw(out);
        let allowed_count = out.count_allowed();
        let vocab_size = self.trie.vocab_size();

        if vocab_size > 0 && allowed_count == vocab_size {
            self.bias_cache.bitmask.copy_from(out)?;
            self.bias_cache.kind = CachedMaskKind::AllAllowed;
            self.bias_cache.valid = true;
            return Ok(MaskResult::AllAllowed);
        }

        if allowed_count == 1 {
            let first_tok = out.first_allowed().expect("count_allowed == 1");
            self.bias_cache.bitmask.copy_from(out)?;
            self.bias_cache.forced_tokens.clear();
            self.bias_cache.forced_tokens.push(first_tok);

            let saved = self.snapshot();
            let mut probe = TokenBitmask::new(vocab_size);
            if self.accept_token_no_cache_clear(first_tok)? {
                for _ in 1..MAX_FORCED_TOKENS {
                    if self.terminated {
                        break;
                    }
                    self.fill_bitmask_raw(&mut probe);
                    if probe.count_allowed() != 1 {
                        break;
                    }
                    let next_tok = probe.first_allowed().expect("count_allowed == 1");
                    if !self.accept_token_no_cache_clear(next_tok)? {
                        break;
                    }
                    self.bias_cache.forced_tokens.push(next_tok);
                }
            }
            self.rollback_state_only(saved)?;
            self.bias_cache.kind = CachedMaskKind::ForcedTokens;
            self.bias_cache.valid = true;
            return Ok(MaskResult::ForcedTokens(&self.bias_cache.forced_tokens));
        }

        self.bias_cache.bitmask.copy_from(out)?;
        self.bias_cache.kind = CachedMaskKind::Bitmask;
        self.bias_cache.valid = true;
        Ok(MaskResult::Bitmask(self.bias_cache.bitmask.words()))
    }

    fn try_accept_token(&mut self, tok: u32) -> Result<bool, VerifyError> {
        let accepted = self.accept_token_no_cache_clear(tok)?;
        if accepted {
            self.bias_cache.clear();
        }
        Ok(accepted)
    }

    fn verify_draft_block(
        &mut self,
        draft: &[u32],
        mask_rows: &mut [TokenBitmask],
    ) -> Result<usize, VerifyError> {
        if mask_rows.len() < draft.len() {
            return Err(VerifyError::TrieBuild(format!(
                "mask_rows len {} < draft len {}",
                mask_rows.len(),
                draft.len()
            )));
        }
        let mut accepted = 0usize;
        for (i, &tok) in draft.iter().enumerate() {
            if tok as usize >= self.trie.vocab_size() {
                return Err(VerifyError::InvalidToken(tok));
            }
            let mask_res = self.compute_mask_into(&mut mask_rows[i])?;
            let allowed = match mask_res {
                MaskResult::Terminated => false,
                MaskResult::AllAllowed => true,
                MaskResult::ForcedTokens(ff) => ff.first().copied() == Some(tok),
                MaskResult::Bitmask(_) => mask_rows[i].is_allowed(tok),
            };
            if !allowed {
                break;
            }
            if !self.try_accept_token(tok)? {
                break;
            }
            accepted += 1;
        }
        Ok(accepted)
    }

    fn is_accepting(&self) -> bool {
        if self.terminated {
            return true;
        }
        match self.frames.as_slice() {
            [Frame::TrailingWs] => true,
            [Frame::Number { phase, .. }] => matches!(
                phase,
                NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
            ),
            [Frame::Enum {
                schema,
                byte_pos,
                lo,
                ..
            }] => {
                matches!(
                    &self.schemas[*schema],
                    SchemaNode::Enum { candidates }
                        if candidates[*lo as usize].len() == *byte_pos as usize
                )
            }
            _ => false,
        }
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

fn resolve_json_pointer<'a>(root: &'a Value, ptr: &str) -> Option<&'a Value> {
    let rest = ptr.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in rest.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&seg)?;
    }
    Some(cur)
}

fn compile_schema_node(
    root: &Value,
    val: &Value,
    arena: &mut Vec<SchemaNode>,
    refs: &mut HashMap<String, usize>,
    depth: usize,
) -> Result<usize, VerifyError> {
    if depth > 64 {
        return Err(VerifyError::InvalidSchema(
            "schema nesting depth exceeds 64".into(),
        ));
    }
    if let Some(b) = val.as_bool() {
        if b {
            let idx = arena.len();
            arena.push(SchemaNode::Any);
            return Ok(idx);
        }
        let idx = arena.len();
        arena.push(SchemaNode::Enum {
            candidates: Vec::new(),
        });
        return Ok(idx);
    }
    let Some(obj) = val.as_object() else {
        return Err(VerifyError::InvalidSchema(
            "schema node must be an object or boolean".into(),
        ));
    };

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        if let Some(&existing) = refs.get(ref_str) {
            return Ok(existing);
        }
        let target = resolve_json_pointer(root, ref_str).ok_or_else(|| {
            VerifyError::InvalidSchema(format!("unresolved $ref {ref_str:?}"))
        })?;
        let placeholder = arena.len();
        arena.push(SchemaNode::Any);
        refs.insert(ref_str.to_string(), placeholder);
        let compiled_idx = compile_schema_node(root, target, arena, refs, depth + 1)?;
        arena[placeholder] = arena[compiled_idx].clone();
        return Ok(placeholder);
    }

    if let Some(const_val) = obj.get("const") {
        let bytes = serde_json::to_vec(const_val)?;
        let idx = arena.len();
        arena.push(SchemaNode::Enum {
            candidates: vec![bytes],
        });
        return Ok(idx);
    }

    if let Some(enum_arr) = obj.get("enum").and_then(Value::as_array) {
        if enum_arr.is_empty() {
            return Err(VerifyError::InvalidSchema("enum cannot be empty".into()));
        }
        if enum_arr.len() > u16::MAX as usize {
            return Err(VerifyError::InvalidSchema("enum exceeds u16::MAX".into()));
        }
        let mut candidates = Vec::with_capacity(enum_arr.len());
        for item in enum_arr {
            candidates.push(serde_json::to_vec(item)?);
        }
        candidates.sort();
        candidates.dedup();
        let idx = arena.len();
        arena.push(SchemaNode::Enum { candidates });
        return Ok(idx);
    }

    if let Some(union_arr) = obj
        .get("anyOf")
        .or_else(|| obj.get("oneOf"))
        .and_then(Value::as_array)
    {
        if union_arr.is_empty() {
            return Err(VerifyError::InvalidSchema("anyOf/oneOf cannot be empty".into()));
        }
        let mut variants = Vec::with_capacity(union_arr.len());
        for v in union_arr {
            variants.push(compile_schema_node(root, v, arena, refs, depth + 1)?);
        }
        let idx = arena.len();
        arena.push(SchemaNode::Union { variants });
        return Ok(idx);
    }

    if let Some(type_arr) = obj.get("type").and_then(Value::as_array) {
        let mut variants = Vec::with_capacity(type_arr.len());
        for t in type_arr {
            let t_str = t.as_str().ok_or_else(|| {
                VerifyError::InvalidSchema("type array entries must be strings".into())
            })?;
            variants.push(compile_primitive_or_compound(
                root, obj, t_str, arena, refs, depth,
            )?);
        }
        let idx = arena.len();
        arena.push(SchemaNode::Union { variants });
        return Ok(idx);
    }

    if let Some(type_str) = obj.get("type").and_then(Value::as_str) {
        return compile_primitive_or_compound(root, obj, type_str, arena, refs, depth);
    }

    if obj.contains_key("properties")
        || obj.contains_key("required")
        || obj.contains_key("additionalProperties")
    {
        return compile_primitive_or_compound(root, obj, "object", arena, refs, depth);
    }
    if obj.contains_key("items") {
        return compile_primitive_or_compound(root, obj, "array", arena, refs, depth);
    }

    let idx = arena.len();
    arena.push(SchemaNode::Any);
    Ok(idx)
}

fn compile_primitive_or_compound(
    root: &Value,
    obj: &serde_json::Map<String, Value>,
    type_name: &str,
    arena: &mut Vec<SchemaNode>,
    refs: &mut HashMap<String, usize>,
    depth: usize,
) -> Result<usize, VerifyError> {
    let node = match type_name {
        "null" => SchemaNode::Null,
        "boolean" => SchemaNode::Bool,
        "integer" => SchemaNode::Integer,
        "number" => SchemaNode::Number,
        "string" => SchemaNode::String,
        "array" => {
            let items = if let Some(item_val) = obj.get("items") {
                compile_schema_node(root, item_val, arena, refs, depth + 1)?
            } else {
                ANY_SCHEMA_SENTINEL
            };
            let min_items = obj.get("minItems").and_then(Value::as_u64).map(|v| v as u32);
            let max_items = obj.get("maxItems").and_then(Value::as_u64).map(|v| v as u32);
            SchemaNode::Array {
                items,
                min_items,
                max_items,
            }
        }
        "object" => {
            let additional = match obj.get("additionalProperties") {
                None | Some(Value::Bool(true)) => AdditionalProps::AllowAny,
                Some(Value::Bool(false)) => AdditionalProps::Forbid,
                Some(schema_val) => AdditionalProps::Schema(compile_schema_node(
                    root,
                    schema_val,
                    arena,
                    refs,
                    depth + 1,
                )?),
            };
            let mut prop_map: BTreeMap<String, usize> = BTreeMap::new();
            if let Some(props_obj) = obj.get("properties").and_then(Value::as_object) {
                for (name, sub) in props_obj {
                    let sub_id = compile_schema_node(root, sub, arena, refs, depth + 1)?;
                    prop_map.insert(name.clone(), sub_id);
                }
            }
            let mut req_names = HashSet::new();
            let mut unsatisfiable = false;
            if let Some(req_arr) = obj.get("required").and_then(Value::as_array) {
                for item in req_arr {
                    let name = item.as_str().ok_or_else(|| {
                        VerifyError::InvalidSchema("required entries must be strings".into())
                    })?;
                    req_names.insert(name.to_string());
                    if !prop_map.contains_key(name) {
                        match additional {
                            AdditionalProps::Forbid => unsatisfiable = true,
                            AdditionalProps::AllowAny => {
                                prop_map.insert(name.to_string(), ANY_SCHEMA_SENTINEL);
                            }
                            AdditionalProps::Schema(s) => {
                                prop_map.insert(name.to_string(), s);
                            }
                        }
                    }
                }
            }

            let mut props = Vec::with_capacity(prop_map.len());
            for (name, schema) in prop_map {
                let quoted_bytes = serde_json::to_vec(&name)?;
                props.push(PropSpec {
                    name,
                    quoted_bytes,
                    schema,
                });
            }
            props.sort_by(|a, b| a.quoted_bytes.cmp(&b.quoted_bytes));
            if props.len() > 128 {
                return Err(VerifyError::InvalidSchema(
                    "object properties exceed 128".into(),
                ));
            }
            let mut required_mask = 0u128;
            for (idx, p) in props.iter().enumerate() {
                if req_names.contains(&p.name) {
                    required_mask |= 1u128 << idx;
                }
            }
            SchemaNode::Object {
                props,
                required_mask,
                additional,
                unsatisfiable,
            }
        }
        other => {
            return Err(VerifyError::InvalidSchema(format!(
                "unsupported schema type {other:?}"
            )));
        }
    };
    let idx = arena.len();
    arena.push(node);
    Ok(idx)
}

// RegexGbnfAutomaton: lazy-DFA regex engine and byte-level Earley GBNF engine.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ByteMask256 {
    words: [u64; 4],
}

impl ByteMask256 {
    const fn empty() -> Self {
        Self { words: [0; 4] }
    }

    #[inline]
    fn set(&mut self, b: u8) {
        self.words[b as usize >> 6] |= 1u64 << (b & 63);
    }

    #[inline]
    fn set_range(&mut self, lo: u8, hi: u8) {
        for b in lo..=hi {
            self.set(b);
        }
    }

    #[inline]
    fn contains(&self, b: u8) -> bool {
        (self.words[b as usize >> 6] >> (b & 63)) & 1 != 0
    }

    fn count_and_single(&self) -> (u32, Option<u8>) {
        let mut total = 0u32;
        let mut only = None;
        for (wi, &w) in self.words.iter().enumerate() {
            let c = w.count_ones();
            total += c;
            if c == 1 && total == 1 {
                only = Some((wi * 64 + w.trailing_zeros() as usize) as u8);
            }
        }
        if total == 1 {
            (1, only)
        } else {
            (total, None)
        }
    }
}

fn compile_unicode_ranges_to_utf8_paths(ranges: &[(u32, u32)]) -> Vec<Vec<(u8, u8)>> {
    fn emit_fixed_len(
        lo: u32,
        hi: u32,
        len: usize,
        is_lead: bool,
        prefix: &mut Vec<(u8, u8)>,
        out: &mut Vec<Vec<(u8, u8)>>,
    ) {
        let encode_byte = |v: u32| -> u8 {
            if !is_lead {
                (0x80 | v) as u8
            } else {
                match len {
                    1 => v as u8,
                    2 => (0xc0 | v) as u8,
                    3 => (0xe0 | v) as u8,
                    4 => (0xf0 | v) as u8,
                    _ => unreachable!(),
                }
            }
        };
        if len == 1 {
            prefix.push((encode_byte(lo), encode_byte(hi)));
            out.push(prefix.clone());
            prefix.pop();
            return;
        }
        let shift = 6 * (len - 1);
        let low_max = (1u32 << shift) - 1;
        let mut p_lo = lo >> shift;
        let mut p_hi = hi >> shift;
        let r_lo = lo & low_max;
        let r_hi = hi & low_max;

        if p_lo == p_hi {
            let b = encode_byte(p_lo);
            prefix.push((b, b));
            emit_fixed_len(r_lo, r_hi, len - 1, false, prefix, out);
            prefix.pop();
            return;
        }

        if r_lo > 0 {
            let b = encode_byte(p_lo);
            prefix.push((b, b));
            emit_fixed_len(r_lo, low_max, len - 1, false, prefix, out);
            prefix.pop();
            p_lo += 1;
        }

        let tail_split = if r_hi < low_max && p_lo <= p_hi {
            let saved_hi = p_hi;
            p_hi = p_hi.saturating_sub(1);
            Some(saved_hi)
        } else {
            None
        };

        if p_lo <= p_hi && (tail_split.is_none() || p_lo < tail_split.unwrap()) {
            let b_lo = encode_byte(p_lo);
            let b_hi = encode_byte(p_hi);
            prefix.push((b_lo, b_hi));
            for _ in 0..(len - 1) {
                prefix.push((0x80, 0xbf));
            }
            out.push(prefix.clone());
            for _ in 0..len {
                prefix.pop();
            }
        }

        if let Some(hi_byte_val) = tail_split {
            let b = encode_byte(hi_byte_val);
            prefix.push((b, b));
            emit_fixed_len(0, r_hi, len - 1, false, prefix, out);
            prefix.pop();
        }
    }

    let mut out = Vec::new();
    let mut prefix = Vec::with_capacity(4);
    let splits = [
        (0x0000u32, 0x007fu32, 1usize),
        (0x0080, 0x07ff, 2),
        (0x0800, 0xd7ff, 3),
        (0xe000, 0xffff, 3),
        (0x10000, 0x10ffff, 4),
    ];
    for &(r_start, r_end) in ranges {
        for &(s_lo, s_hi, len) in &splits {
            let lo = r_start.max(s_lo);
            let hi = r_end.min(s_hi);
            if lo <= hi {
                emit_fixed_len(lo, hi, len, true, &mut prefix, &mut out);
            }
        }
    }
    out
}

fn normalize_and_complement(ranges: &mut Vec<(u32, u32)>, negate: bool) {
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for &(mut lo, mut hi) in ranges.iter() {
        if lo > hi {
            continue;
        }
        lo = lo.min(0x10ffff);
        hi = hi.min(0x10ffff);
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    if !negate {
        *ranges = merged;
        return;
    }
    let mut comp = Vec::new();
    let mut cursor = 0u32;
    for (lo, hi) in merged {
        if cursor < lo {
            comp.push((cursor, lo - 1));
        }
        cursor = hi.saturating_add(1);
    }
    if cursor <= 0x10ffff {
        comp.push((cursor, 0x10ffff));
    }
    *ranges = comp;
}

// --- Regex NFA -> Lazy DFA ---

#[derive(Clone, Debug)]
enum NfaState {
    Accept,
    Epsilon(Vec<usize>),
    ByteRange(u8, u8, usize),
}

#[derive(Clone, Debug)]
struct DfaState {
    nfa_set: Vec<usize>,
    accepting: bool,
    expanded: bool,
    trans: [u32; 256],
    allowed_count: u32,
    single_byte: Option<u8>,
}

const DFA_DEAD: u32 = u32::MAX - 1;
const DFA_UNCOMPUTED: u32 = u32::MAX;

#[derive(Clone, Debug)]
struct RegexDfaEngine {
    nfa: Vec<NfaState>,
    can_reach_accept: Vec<bool>,
    dfa: Vec<DfaState>,
    nfa_to_dfa: HashMap<Vec<usize>, u32>,
    state_stack: Vec<u32>,
}

#[derive(Clone, Debug)]
enum RegexAst {
    Empty,
    Utf8Paths(Vec<Vec<(u8, u8)>>),
    Concat(Vec<RegexAst>),
    Alt(Vec<RegexAst>),
    Repeat {
        inner: Box<RegexAst>,
        min: usize,
        max: Option<usize>,
    },
}

struct RegexParser<'a> {
    chars: Vec<char>,
    pos: usize,
    dotall: bool,
    case_insensitive: bool,
    pattern: &'a str,
}

impl<'a> RegexParser<'a> {
    fn parse(pattern: &'a str) -> Result<RegexAst, VerifyError> {
        let mut rest = pattern;
        let mut dotall = false;
        let mut case_insensitive = false;
        while let Some(after) = rest.strip_prefix("(?") {
            if let Some(close) = after.find(')') {
                let flags = &after[..close];
                if !flags.is_empty() && flags.chars().all(|c| matches!(c, 's' | 'i' | 'm' | 'u')) {
                    dotall |= flags.contains('s');
                    case_insensitive |= flags.contains('i');
                    rest = &after[close + 1..];
                    continue;
                }
            }
            break;
        }
        if let Some(stripped) = rest.strip_prefix('^') {
            rest = stripped;
        }
        if let Some(stripped) = rest.strip_suffix('$')
            && !stripped.ends_with('\\')
        {
            rest = stripped;
        }
        let mut p = Self {
            chars: rest.chars().collect(),
            pos: 0,
            dotall,
            case_insensitive,
            pattern,
        };
        let ast = p.parse_alt()?;
        if p.pos != p.chars.len() {
            return Err(VerifyError::InvalidGrammar(format!(
                "unexpected trailing regex char at {}: {:?}",
                p.pos, p.pattern
            )));
        }
        Ok(ast)
    }

    fn parse_alt(&mut self) -> Result<RegexAst, VerifyError> {
        let mut branches = vec![self.parse_concat()?];
        while self.pos < self.chars.len() && self.chars[self.pos] == '|' {
            self.pos += 1;
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(RegexAst::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<RegexAst, VerifyError> {
        let mut seq = Vec::new();
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.parse_atom()?;
            let repeated = self.parse_quantifier(atom)?;
            seq.push(repeated);
        }
        Ok(match seq.len() {
            0 => RegexAst::Empty,
            1 => seq.pop().unwrap(),
            _ => RegexAst::Concat(seq),
        })
    }

    fn parse_atom(&mut self) -> Result<RegexAst, VerifyError> {
        let c = self.chars[self.pos];
        match c {
            '(' => {
                self.pos += 1;
                if self.chars.get(self.pos) == Some(&'?')
                    && self.chars.get(self.pos + 1) == Some(&':')
                {
                    self.pos += 2;
                }
                let inner = self.parse_alt()?;
                if self.chars.get(self.pos) != Some(&')') {
                    return Err(VerifyError::InvalidGrammar("unclosed regex group".into()));
                }
                self.pos += 1;
                Ok(inner)
            }
            '[' => self.parse_char_class(),
            '.' => {
                self.pos += 1;
                let mut ranges = if self.dotall {
                    vec![(0u32, 0x10ffffu32)]
                } else {
                    vec![(0u32, 0x09u32), (0x0bu32, 0x10ffffu32)]
                };
                normalize_and_complement(&mut ranges, false);
                Ok(RegexAst::Utf8Paths(compile_unicode_ranges_to_utf8_paths(
                    &ranges,
                )))
            }
            '\\' => {
                self.pos += 1;
                let mut ranges = self.parse_escape_ranges(false)?;
                normalize_and_complement(&mut ranges, false);
                Ok(RegexAst::Utf8Paths(compile_unicode_ranges_to_utf8_paths(
                    &ranges,
                )))
            }
            '^' | '$' => {
                self.pos += 1;
                Ok(RegexAst::Empty)
            }
            '*' | '+' | '?' | '{' => Err(VerifyError::InvalidGrammar(format!(
                "dangling quantifier {c:?} in regex"
            ))),
            ch => {
                self.pos += 1;
                let mut ranges = if self.case_insensitive && ch.is_ascii_alphabetic() {
                    let lo = ch.to_ascii_lowercase() as u32;
                    let up = ch.to_ascii_uppercase() as u32;
                    vec![(lo, lo), (up, up)]
                } else {
                    vec![(ch as u32, ch as u32)]
                };
                normalize_and_complement(&mut ranges, false);
                Ok(RegexAst::Utf8Paths(compile_unicode_ranges_to_utf8_paths(
                    &ranges,
                )))
            }
        }
    }

    fn parse_escape_ranges(&mut self, in_class: bool) -> Result<Vec<(u32, u32)>, VerifyError> {
        let Some(&esc) = self.chars.get(self.pos) else {
            return Err(VerifyError::InvalidGrammar("trailing backslash".into()));
        };
        self.pos += 1;
        let out = match esc {
            'd' => vec![(b'0' as u32, b'9' as u32)],
            'D' => vec![(0, b'0' as u32 - 1), (b'9' as u32 + 1, 0x10ffff)],
            'w' => vec![
                (b'0' as u32, b'9' as u32),
                (b'A' as u32, b'Z' as u32),
                (b'_' as u32, b'_' as u32),
                (b'a' as u32, b'z' as u32),
            ],
            'W' => {
                let mut r = vec![
                    (b'0' as u32, b'9' as u32),
                    (b'A' as u32, b'Z' as u32),
                    (b'_' as u32, b'_' as u32),
                    (b'a' as u32, b'z' as u32),
                ];
                normalize_and_complement(&mut r, true);
                r
            }
            's' => vec![
                (0x09, 0x0d),
                (0x20, 0x20),
            ],
            'S' => {
                let mut r = vec![(0x09, 0x0d), (0x20, 0x20)];
                normalize_and_complement(&mut r, true);
                r
            }
            'n' => vec![(b'\n' as u32, b'\n' as u32)],
            'r' => vec![(b'\r' as u32, b'\r' as u32)],
            't' => vec![(b'\t' as u32, b'\t' as u32)],
            'x' => {
                let code = self.parse_hex_cp(2)?;
                vec![(code, code)]
            }
            'u' => {
                let code = self.parse_hex_cp(4)?;
                vec![(code, code)]
            }
            ch => {
                let _ = in_class;
                vec![(ch as u32, ch as u32)]
            }
        };
        Ok(out)
    }

    fn parse_hex_cp(&mut self, digits: usize) -> Result<u32, VerifyError> {
        let mut acc = 0u32;
        for _ in 0..digits {
            let Some(&ch) = self.chars.get(self.pos) else {
                return Err(VerifyError::InvalidGrammar("truncated hex escape".into()));
            };
            let nib = ch
                .to_digit(16)
                .ok_or_else(|| VerifyError::InvalidGrammar("invalid hex digit".into()))?;
            acc = (acc << 4) | nib;
            self.pos += 1;
        }
        Ok(acc)
    }

    fn parse_char_class(&mut self) -> Result<RegexAst, VerifyError> {
        self.pos += 1;
        let negate = if self.chars.get(self.pos) == Some(&'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        let mut first = true;
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if c == ']' && !first {
                self.pos += 1;
                normalize_and_complement(&mut ranges, negate);
                return Ok(RegexAst::Utf8Paths(compile_unicode_ranges_to_utf8_paths(
                    &ranges,
                )));
            }
            first = false;
            let start_ranges = if c == '\\' {
                self.pos += 1;
                self.parse_escape_ranges(true)?
            } else {
                self.pos += 1;
                vec![(c as u32, c as u32)]
            };

            if start_ranges.len() == 1
                && start_ranges[0].0 == start_ranges[0].1
                && self.chars.get(self.pos) == Some(&'-')
                && self.chars.get(self.pos + 1) != Some(&']')
            {
                self.pos += 1;
                let end_cp = if self.chars.get(self.pos) == Some(&'\\') {
                    self.pos += 1;
                    let er = self.parse_escape_ranges(true)?;
                    if er.len() != 1 || er[0].0 != er[0].1 {
                        return Err(VerifyError::InvalidGrammar(
                            "invalid range endpoint in char class".into(),
                        ));
                    }
                    er[0].0
                } else if let Some(&ec) = self.chars.get(self.pos) {
                    self.pos += 1;
                    ec as u32
                } else {
                    return Err(VerifyError::InvalidGrammar("unclosed char class".into()));
                };
                if start_ranges[0].0 > end_cp {
                    return Err(VerifyError::InvalidGrammar(
                        "inverted char class range".into(),
                    ));
                }
                ranges.push((start_ranges[0].0, end_cp));
            } else {
                ranges.extend(start_ranges);
            }
        }
        Err(VerifyError::InvalidGrammar("unclosed char class".into()))
    }

    fn parse_quantifier(&mut self, atom: RegexAst) -> Result<RegexAst, VerifyError> {
        let Some(&q) = self.chars.get(self.pos) else {
            return Ok(atom);
        };
        let (min, max) = match q {
            '*' => {
                self.pos += 1;
                (0, None)
            }
            '+' => {
                self.pos += 1;
                (1, None)
            }
            '?' => {
                self.pos += 1;
                (0, Some(1))
            }
            '{' => {
                let save = self.pos;
                self.pos += 1;
                let mut n1 = 0usize;
                let mut any1 = false;
                while let Some(&d) = self.chars.get(self.pos) {
                    if let Some(dig) = d.to_digit(10) {
                        n1 = n1.saturating_mul(10).saturating_add(dig as usize);
                        any1 = true;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if !any1 {
                    self.pos = save;
                    return Ok(atom);
                }
                let (min, max) = if self.chars.get(self.pos) == Some(&'}') {
                    self.pos += 1;
                    (n1, Some(n1))
                } else if self.chars.get(self.pos) == Some(&',') {
                    self.pos += 1;
                    if self.chars.get(self.pos) == Some(&'}') {
                        self.pos += 1;
                        (n1, None)
                    } else {
                        let mut n2 = 0usize;
                        let mut any2 = false;
                        while let Some(&d) = self.chars.get(self.pos) {
                            if let Some(dig) = d.to_digit(10) {
                                n2 = n2.saturating_mul(10).saturating_add(dig as usize);
                                any2 = true;
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        if !any2 || self.chars.get(self.pos) != Some(&'}') {
                            return Err(VerifyError::InvalidGrammar(
                                "malformed {m,n} quantifier".into(),
                            ));
                        }
                        self.pos += 1;
                        if n2 < n1 {
                            return Err(VerifyError::InvalidGrammar(
                                "invalid {m,n} bounds".into(),
                            ));
                        }
                        (n1, Some(n2))
                    }
                } else {
                    return Err(VerifyError::InvalidGrammar("unclosed {m,n}".into()));
                };
                if max.unwrap_or(min) > 256 {
                    return Err(VerifyError::InvalidGrammar(
                        "quantifier bound exceeds 256".into(),
                    ));
                }
                (min, max)
            }
            _ => return Ok(atom),
        };
        if self.chars.get(self.pos) == Some(&'?') {
            self.pos += 1;
        }
        Ok(RegexAst::Repeat {
            inner: Box::new(atom),
            min,
            max,
        })
    }
}

fn compile_regex_ast_to_nfa(ast: &RegexAst, nfa: &mut Vec<NfaState>) -> (usize, usize) {
    fn new_eps(nfa: &mut Vec<NfaState>) -> usize {
        let idx = nfa.len();
        nfa.push(NfaState::Epsilon(Vec::new()));
        idx
    }

    fn patch_eps(nfa: &mut [NfaState], from: usize, to: usize) {
        if let NfaState::Epsilon(targets) = &mut nfa[from] {
            targets.push(to);
        }
    }

    match ast {
        RegexAst::Empty => {
            let s = new_eps(nfa);
            let e = new_eps(nfa);
            patch_eps(nfa, s, e);
            (s, e)
        }
        RegexAst::Utf8Paths(paths) => {
            let s = new_eps(nfa);
            let e = new_eps(nfa);
            for path in paths {
                let mut cur = s;
                for (idx, &(lo, hi)) in path.iter().enumerate() {
                    let next = if idx + 1 == path.len() {
                        e
                    } else {
                        new_eps(nfa)
                    };
                    let edge_state = nfa.len();
                    nfa.push(NfaState::ByteRange(lo, hi, next));
                    patch_eps(nfa, cur, edge_state);
                    cur = next;
                }
            }
            (s, e)
        }
        RegexAst::Concat(items) => {
            if items.is_empty() {
                return compile_regex_ast_to_nfa(&RegexAst::Empty, nfa);
            }
            let (first_s, mut prev_e) = compile_regex_ast_to_nfa(&items[0], nfa);
            for item in &items[1..] {
                let (cs, ce) = compile_regex_ast_to_nfa(item, nfa);
                patch_eps(nfa, prev_e, cs);
                prev_e = ce;
            }
            (first_s, prev_e)
        }
        RegexAst::Alt(branches) => {
            let s = new_eps(nfa);
            let e = new_eps(nfa);
            for b in branches {
                let (bs, be) = compile_regex_ast_to_nfa(b, nfa);
                patch_eps(nfa, s, bs);
                patch_eps(nfa, be, e);
            }
            (s, e)
        }
        RegexAst::Repeat { inner, min, max } => {
            let mut parts = Vec::new();
            for _ in 0..*min {
                parts.push(compile_regex_ast_to_nfa(inner, nfa));
            }
            match max {
                Some(mx) => {
                    for _ in *min..*mx {
                        let s = new_eps(nfa);
                        let e = new_eps(nfa);
                        let (is, ie) = compile_regex_ast_to_nfa(inner, nfa);
                        patch_eps(nfa, s, is);
                        patch_eps(nfa, s, e);
                        patch_eps(nfa, ie, e);
                        parts.push((s, e));
                    }
                }
                None => {
                    let s = new_eps(nfa);
                    let e = new_eps(nfa);
                    let (is, ie) = compile_regex_ast_to_nfa(inner, nfa);
                    patch_eps(nfa, s, is);
                    patch_eps(nfa, s, e);
                    patch_eps(nfa, ie, is);
                    patch_eps(nfa, ie, e);
                    parts.push((s, e));
                }
            }
            if parts.is_empty() {
                return compile_regex_ast_to_nfa(&RegexAst::Empty, nfa);
            }
            let first_s = parts[0].0;
            let mut prev_e = parts[0].1;
            for &(ps, pe) in &parts[1..] {
                patch_eps(nfa, prev_e, ps);
                prev_e = pe;
            }
            (first_s, prev_e)
        }
    }
}

impl RegexDfaEngine {
    fn compile(pattern: &str) -> Result<Self, VerifyError> {
        regex::Regex::new(pattern).map_err(|source| VerifyError::InvalidRegex {
            pattern: pattern.to_string(),
            source,
        })?;
        let ast = RegexParser::parse(pattern)?;
        let mut nfa = Vec::new();
        let (start, end) = compile_regex_ast_to_nfa(&ast, &mut nfa);
        let accept = nfa.len();
        nfa.push(NfaState::Accept);
        if let NfaState::Epsilon(targets) = &mut nfa[end] {
            targets.push(accept);
        }

        let mut rev_edges = vec![Vec::new(); nfa.len()];
        for (src, st) in nfa.iter().enumerate() {
            match st {
                NfaState::Accept => {}
                NfaState::Epsilon(targets) => {
                    for &dst in targets {
                        rev_edges[dst].push(src);
                    }
                }
                NfaState::ByteRange(_, _, dst) => {
                    rev_edges[*dst].push(src);
                }
            }
        }
        let mut can_reach_accept = vec![false; nfa.len()];
        let mut q = VecDeque::new();
        can_reach_accept[accept] = true;
        q.push_back(accept);
        while let Some(u) = q.pop_front() {
            for &prev in &rev_edges[u] {
                if !can_reach_accept[prev] {
                    can_reach_accept[prev] = true;
                    q.push_back(prev);
                }
            }
        }

        let mut engine = Self {
            nfa,
            can_reach_accept,
            dfa: Vec::new(),
            nfa_to_dfa: HashMap::new(),
            state_stack: Vec::with_capacity(256),
        };
        let init_id = engine.intern_closure(&[start]);
        engine.state_stack.push(init_id);
        Ok(engine)
    }

    fn intern_closure(&mut self, seeds: &[usize]) -> u32 {
        let mut visited = Vec::new();
        let mut stack: Vec<usize> = Vec::new();
        for &s in seeds {
            if self.can_reach_accept[s] && !visited.contains(&s) {
                visited.push(s);
                stack.push(s);
            }
        }
        while let Some(u) = stack.pop() {
            if let NfaState::Epsilon(targets) = &self.nfa[u] {
                for &v in targets {
                    if self.can_reach_accept[v] && !visited.contains(&v) {
                        visited.push(v);
                        stack.push(v);
                    }
                }
            }
        }
        if visited.is_empty() {
            return DFA_DEAD;
        }
        visited.sort_unstable();
        if let Some(&id) = self.nfa_to_dfa.get(&visited) {
            return id;
        }
        let accepting = visited
            .iter()
            .any(|&s| matches!(self.nfa[s], NfaState::Accept));
        let id = self.dfa.len() as u32;
        self.nfa_to_dfa.insert(visited.clone(), id);
        self.dfa.push(DfaState {
            nfa_set: visited,
            accepting,
            expanded: false,
            trans: [DFA_UNCOMPUTED; 256],
            allowed_count: 0,
            single_byte: None,
        });
        id
    }

    fn ensure_expanded(&mut self, dfa_id: u32) {
        if dfa_id == DFA_DEAD || self.dfa[dfa_id as usize].expanded {
            return;
        }
        let nfa_set = self.dfa[dfa_id as usize].nfa_set.clone();
        let mut buckets: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
        for s in nfa_set {
            if let NfaState::ByteRange(lo, hi, next) = self.nfa[s]
                && self.can_reach_accept[next]
            {
                for b in lo..=hi {
                    buckets[b as usize].push(next);
                }
            }
        }
        let mut trans = [DFA_DEAD; 256];
        let mut allowed_count = 0u32;
        let mut single_byte = None;
        for (b, seeds) in buckets.iter().enumerate() {
            if !seeds.is_empty() {
                let target = self.intern_closure(seeds);
                trans[b] = target;
                if target != DFA_DEAD {
                    allowed_count += 1;
                    single_byte = Some(b as u8);
                }
            }
        }
        let st = &mut self.dfa[dfa_id as usize];
        st.trans = trans;
        st.allowed_count = allowed_count;
        st.single_byte = if allowed_count == 1 { single_byte } else { None };
        st.expanded = true;
    }

    fn current_state(&self) -> u32 {
        *self.state_stack.last().unwrap_or(&DFA_DEAD)
    }

    fn is_accepting(&self) -> bool {
        let s = self.current_state();
        s != DFA_DEAD && self.dfa[s as usize].accepting
    }

    fn step_byte(&mut self, b: u8) -> bool {
        let cur = self.current_state();
        if cur == DFA_DEAD {
            return false;
        }
        self.ensure_expanded(cur);
        let next = self.dfa[cur as usize].trans[b as usize];
        if next == DFA_DEAD {
            return false;
        }
        self.state_stack.push(next);
        true
    }

    fn rollback_to_byte(&mut self, byte_depth: usize) {
        self.state_stack.truncate(byte_depth + 1);
    }

    fn forced_literal_bytes(&mut self) -> Vec<u8> {
        let mut cur = self.current_state();
        let mut out = Vec::new();
        for _ in 0..MAX_FORCED_RUN_BYTES {
            if cur == DFA_DEAD || self.dfa[cur as usize].accepting {
                break;
            }
            self.ensure_expanded(cur);
            if self.dfa[cur as usize].allowed_count != 1 {
                break;
            }
            let b = self.dfa[cur as usize].single_byte.unwrap();
            out.push(b);
            cur = self.dfa[cur as usize].trans[b as usize];
        }
        out
    }
}

// --- GBNF Parser + Byte-Earley Engine ---

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GbnfSym {
    ByteRange(u8, u8),
    NonTerm(u16),
}

#[derive(Clone, Debug)]
struct GbnfGrammar {
    root_rule: u16,
    rules: Vec<Vec<Vec<GbnfSym>>>,
    nullable: Vec<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct EarleyItem {
    rule: u16,
    prod: u16,
    dot: u16,
    origin: u32,
}

#[derive(Clone, Debug)]
struct GbnfEarleyEngine {
    grammar: GbnfGrammar,
    charts: Vec<Vec<EarleyItem>>,
}

struct GbnfBuilder {
    name_to_id: HashMap<String, u16>,
    rules: Vec<Vec<Vec<GbnfSym>>>,
    defined: Vec<bool>,
}

impl GbnfBuilder {
    fn new() -> Self {
        Self {
            name_to_id: HashMap::new(),
            rules: Vec::new(),
            defined: Vec::new(),
        }
    }

    fn intern_rule(&mut self, name: &str) -> u16 {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = self.rules.len() as u16;
        self.name_to_id.insert(name.to_string(), id);
        self.rules.push(Vec::new());
        self.defined.push(false);
        id
    }

    fn fresh_synth(&mut self) -> u16 {
        let id = self.rules.len() as u16;
        self.rules.push(Vec::new());
        self.defined.push(true);
        id
    }
}

struct GbnfLexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> GbnfLexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else if b == b'#' {
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn is_ident_byte(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
    }

    fn peek_is_rule_lhs(&self) -> bool {
        let mut k = self.pos;
        if k >= self.bytes.len() || !(self.bytes[k].is_ascii_alphabetic() || self.bytes[k] == b'_')
        {
            return false;
        }
        while k < self.bytes.len() && Self::is_ident_byte(self.bytes[k]) {
            k += 1;
        }
        while k < self.bytes.len() && (self.bytes[k] == b' ' || self.bytes[k] == b'\t') {
            k += 1;
        }
        self.bytes.get(k..k + 3) == Some(b"::=")
    }

    fn read_ident(&mut self) -> Result<String, VerifyError> {
        let start = self.pos;
        while self.pos < self.bytes.len() && Self::is_ident_byte(self.bytes[self.pos]) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(VerifyError::InvalidGrammar("expected rule identifier".into()));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn read_escape_char(&mut self) -> Result<char, VerifyError> {
        if self.pos >= self.bytes.len() {
            return Err(VerifyError::InvalidGrammar("truncated GBNF escape".into()));
        }
        let esc = self.bytes[self.pos];
        self.pos += 1;
        let ch = match esc {
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'\\' => '\\',
            b'"' => '"',
            b'\'' => '\'',
            b']' => ']',
            b'[' => '[',
            b'-' => '-',
            b'x' => {
                let cp = self.read_hex(2)?;
                char::from_u32(cp)
                    .ok_or_else(|| VerifyError::InvalidGrammar("invalid \\x escape".into()))?
            }
            b'u' => {
                let cp = self.read_hex(4)?;
                char::from_u32(cp)
                    .ok_or_else(|| VerifyError::InvalidGrammar("invalid \\u escape".into()))?
            }
            b'U' => {
                let cp = self.read_hex(8)?;
                char::from_u32(cp)
                    .ok_or_else(|| VerifyError::InvalidGrammar("invalid \\U escape".into()))?
            }
            other => other as char,
        };
        Ok(ch)
    }

    fn read_hex(&mut self, digits: usize) -> Result<u32, VerifyError> {
        let slice = self
            .src
            .get(self.pos..self.pos + digits)
            .ok_or_else(|| VerifyError::InvalidGrammar("truncated hex escape".into()))?;
        let v = u32::from_str_radix(slice, 16)
            .map_err(|_| VerifyError::InvalidGrammar("invalid hex escape".into()))?;
        self.pos += digits;
        Ok(v)
    }

    fn read_string_bytes(&mut self) -> Result<Vec<u8>, VerifyError> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out.into_bytes());
            }
            if b == b'\\' {
                self.pos += 1;
                out.push(self.read_escape_char()?);
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| VerifyError::InvalidGrammar("invalid utf8 in GBNF".into()))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(VerifyError::InvalidGrammar("unclosed GBNF string literal".into()))
    }

    fn read_char_class_ranges(&mut self) -> Result<Vec<(u32, u32)>, VerifyError> {
        self.pos += 1;
        let negate = if self.bytes.get(self.pos) == Some(&b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        let mut first = true;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b']' && !first {
                self.pos += 1;
                normalize_and_complement(&mut ranges, negate);
                return Ok(ranges);
            }
            first = false;
            let start_cp = if b == b'\\' {
                self.pos += 1;
                self.read_escape_char()? as u32
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| VerifyError::InvalidGrammar("invalid utf8 in class".into()))?;
                self.pos += ch.len_utf8();
                ch as u32
            };
            if self.bytes.get(self.pos) == Some(&b'-') && self.bytes.get(self.pos + 1) != Some(&b']')
            {
                self.pos += 1;
                let end_cp = if self.bytes.get(self.pos) == Some(&b'\\') {
                    self.pos += 1;
                    self.read_escape_char()? as u32
                } else {
                    let ch = self.src[self.pos..]
                        .chars()
                        .next()
                        .ok_or_else(|| VerifyError::InvalidGrammar("unclosed char class".into()))?;
                    self.pos += ch.len_utf8();
                    ch as u32
                };
                if start_cp > end_cp {
                    return Err(VerifyError::InvalidGrammar("inverted GBNF range".into()));
                }
                ranges.push((start_cp, end_cp));
            } else {
                ranges.push((start_cp, start_cp));
            }
        }
        Err(VerifyError::InvalidGrammar("unclosed GBNF char class".into()))
    }
}

fn parse_gbnf_grammar(src: &str) -> Result<GbnfGrammar, VerifyError> {
    let mut lex = GbnfLexer::new(src);
    let mut builder = GbnfBuilder::new();
    let mut first_rule = None;

    loop {
        lex.skip_ws_and_comments();
        if lex.pos >= lex.bytes.len() {
            break;
        }
        let lhs = lex.read_ident()?;
        let rule_id = builder.intern_rule(&lhs);
        if first_rule.is_none() {
            first_rule = Some(rule_id);
        }
        lex.skip_ws_and_comments();
        if lex.bytes.get(lex.pos..lex.pos + 3) != Some(b"::=") {
            return Err(VerifyError::InvalidGrammar(format!(
                "expected ::= after rule {lhs:?}"
            )));
        }
        lex.pos += 3;
        builder.defined[rule_id as usize] = true;
        let prods = parse_gbnf_alt(&mut lex, &mut builder, false)?;
        builder.rules[rule_id as usize].extend(prods);
    }

    let root_rule = builder
        .name_to_id
        .get("root")
        .copied()
        .or(first_rule)
        .ok_or_else(|| VerifyError::InvalidGrammar("empty GBNF grammar".into()))?;

    for (name, &id) in &builder.name_to_id {
        if !builder.defined[id as usize] {
            return Err(VerifyError::InvalidGrammar(format!(
                "undefined GBNF rule {name:?}"
            )));
        }
    }

    let n = builder.rules.len();
    let mut productive = vec![false; n];
    loop {
        let mut changed = false;
        for (r, prods) in builder.rules.iter().enumerate() {
            if productive[r] {
                continue;
            }
            if prods.iter().any(|prod| {
                prod.iter().all(|sym| match *sym {
                    GbnfSym::ByteRange(_, _) => true,
                    GbnfSym::NonTerm(nt) => productive[nt as usize],
                })
            }) {
                productive[r] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if !productive[root_rule as usize] {
        return Err(VerifyError::InvalidGrammar(
            "root rule derives no terminal strings".into(),
        ));
    }
    for prods in &mut builder.rules {
        prods.retain(|prod| {
            prod.iter().all(|sym| match *sym {
                GbnfSym::ByteRange(_, _) => true,
                GbnfSym::NonTerm(nt) => productive[nt as usize],
            })
        });
    }

    let mut nullable = vec![false; n];
    loop {
        let mut changed = false;
        for (r, prods) in builder.rules.iter().enumerate() {
            if nullable[r] {
                continue;
            }
            if prods.iter().any(|prod| {
                prod.iter().all(|sym| match *sym {
                    GbnfSym::ByteRange(_, _) => false,
                    GbnfSym::NonTerm(nt) => nullable[nt as usize],
                })
            }) {
                nullable[r] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    Ok(GbnfGrammar {
        root_rule,
        rules: builder.rules,
        nullable,
    })
}

fn parse_gbnf_alt(
    lex: &mut GbnfLexer<'_>,
    builder: &mut GbnfBuilder,
    in_parens: bool,
) -> Result<Vec<Vec<GbnfSym>>, VerifyError> {
    let mut alts = vec![parse_gbnf_seq(lex, builder, in_parens)?];
    loop {
        lex.skip_ws_and_comments();
        if lex.bytes.get(lex.pos) == Some(&b'|') {
            lex.pos += 1;
            alts.push(parse_gbnf_seq(lex, builder, in_parens)?);
        } else {
            break;
        }
    }
    Ok(alts)
}

fn parse_gbnf_seq(
    lex: &mut GbnfLexer<'_>,
    builder: &mut GbnfBuilder,
    in_parens: bool,
) -> Result<Vec<GbnfSym>, VerifyError> {
    let mut syms = Vec::new();
    loop {
        lex.skip_ws_and_comments();
        if lex.pos >= lex.bytes.len() {
            break;
        }
        let b = lex.bytes[lex.pos];
        if b == b'|' {
            break;
        }
        if b == b')' {
            if in_parens {
                break;
            }
            return Err(VerifyError::InvalidGrammar("unexpected ')' in GBNF".into()));
        }
        if !in_parens && lex.peek_is_rule_lhs() {
            break;
        }

        let elem_sym = match b {
            b'"' => {
                let lit = lex.read_string_bytes()?;
                if lit.len() == 1 {
                    GbnfSym::ByteRange(lit[0], lit[0])
                } else {
                    let s_id = builder.fresh_synth();
                    let prod: Vec<GbnfSym> =
                        lit.into_iter().map(|c| GbnfSym::ByteRange(c, c)).collect();
                    builder.rules[s_id as usize].push(prod);
                    GbnfSym::NonTerm(s_id)
                }
            }
            b'[' => {
                let ranges = lex.read_char_class_ranges()?;
                let paths = compile_unicode_ranges_to_utf8_paths(&ranges);
                let s_id = builder.fresh_synth();
                for path in paths {
                    builder.rules[s_id as usize].push(
                        path.into_iter()
                            .map(|(lo, hi)| GbnfSym::ByteRange(lo, hi))
                            .collect(),
                    );
                }
                GbnfSym::NonTerm(s_id)
            }
            b'.' => {
                lex.pos += 1;
                let mut ranges = vec![(0u32, 0x10ffffu32)];
                normalize_and_complement(&mut ranges, false);
                let paths = compile_unicode_ranges_to_utf8_paths(&ranges);
                let s_id = builder.fresh_synth();
                for path in paths {
                    builder.rules[s_id as usize].push(
                        path.into_iter()
                            .map(|(lo, hi)| GbnfSym::ByteRange(lo, hi))
                            .collect(),
                    );
                }
                GbnfSym::NonTerm(s_id)
            }
            b'(' => {
                lex.pos += 1;
                let inner_prods = parse_gbnf_alt(lex, builder, true)?;
                lex.skip_ws_and_comments();
                if lex.bytes.get(lex.pos) != Some(&b')') {
                    return Err(VerifyError::InvalidGrammar("unclosed '(' in GBNF".into()));
                }
                lex.pos += 1;
                let s_id = builder.fresh_synth();
                builder.rules[s_id as usize] = inner_prods;
                GbnfSym::NonTerm(s_id)
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let name = lex.read_ident()?;
                let ref_id = builder.intern_rule(&name);
                GbnfSym::NonTerm(ref_id)
            }
            other => {
                return Err(VerifyError::InvalidGrammar(format!(
                    "unexpected byte 0x{other:02x} in GBNF"
                )));
            }
        };

        lex.skip_ws_and_comments();
        let final_sym = match lex.bytes.get(lex.pos).copied() {
            Some(b'?') => {
                lex.pos += 1;
                let s_id = builder.fresh_synth();
                builder.rules[s_id as usize] = vec![Vec::new(), vec![elem_sym]];
                GbnfSym::NonTerm(s_id)
            }
            Some(b'*') => {
                lex.pos += 1;
                let s_id = builder.fresh_synth();
                builder.rules[s_id as usize] =
                    vec![Vec::new(), vec![GbnfSym::NonTerm(s_id), elem_sym]];
                GbnfSym::NonTerm(s_id)
            }
            Some(b'+') => {
                lex.pos += 1;
                let s_id = builder.fresh_synth();
                builder.rules[s_id as usize] =
                    vec![vec![elem_sym], vec![GbnfSym::NonTerm(s_id), elem_sym]];
                GbnfSym::NonTerm(s_id)
            }
            _ => elem_sym,
        };
        syms.push(final_sym);
    }
    Ok(syms)
}

impl GbnfEarleyEngine {
    fn compile(src: &str) -> Result<Self, VerifyError> {
        let grammar = parse_gbnf_grammar(src)?;
        let mut init = Vec::new();
        for p_idx in 0..grammar.rules[grammar.root_rule as usize].len() {
            init.push(EarleyItem {
                rule: grammar.root_rule,
                prod: p_idx as u16,
                dot: 0,
                origin: 0,
            });
        }
        let mut charts: Vec<Vec<EarleyItem>> = Vec::with_capacity(256);
        Self::close_chart(&grammar, &charts, 0, &mut init);
        charts.push(init);
        Ok(Self { grammar, charts })
    }

    fn close_chart(
        grammar: &GbnfGrammar,
        prev_charts: &[Vec<EarleyItem>],
        cur_pos: u32,
        chart: &mut Vec<EarleyItem>,
    ) {
        let mut seen: HashSet<EarleyItem> = chart.iter().copied().collect();
        let mut idx = 0usize;
        while idx < chart.len() {
            let item = chart[idx];
            idx += 1;
            let prod = &grammar.rules[item.rule as usize][item.prod as usize];
            if (item.dot as usize) < prod.len() {
                if let GbnfSym::NonTerm(nt) = prod[item.dot as usize] {
                    for p_idx in 0..grammar.rules[nt as usize].len() {
                        let pred = EarleyItem {
                            rule: nt,
                            prod: p_idx as u16,
                            dot: 0,
                            origin: cur_pos,
                        };
                        if seen.insert(pred) {
                            chart.push(pred);
                        }
                    }
                    // Aycock-Horspool: advance past nullable nonterminals within the same chart.
                    if grammar.nullable[nt as usize] {
                        let adv = EarleyItem {
                            dot: item.dot + 1,
                            ..item
                        };
                        if seen.insert(adv) {
                            chart.push(adv);
                        }
                    }
                }
            } else {
                let origin_items: &[EarleyItem] = if item.origin == cur_pos {
                    chart.as_slice()
                } else {
                    prev_charts[item.origin as usize].as_slice()
                };
                // Collect advances into temp buf when reading `chart` as `origin_items`.
                let mut to_add = Vec::new();
                for &caller in origin_items {
                    let caller_prod = &grammar.rules[caller.rule as usize][caller.prod as usize];
                    if caller_prod.get(caller.dot as usize)
                        == Some(&GbnfSym::NonTerm(item.rule))
                    {
                        to_add.push(EarleyItem {
                            dot: caller.dot + 1,
                            ..caller
                        });
                    }
                }
                for adv in to_add {
                    if seen.insert(adv) {
                        chart.push(adv);
                    }
                }
            }
        }
    }

    fn allowed_mask(&self) -> ByteMask256 {
        let mut mask = ByteMask256::empty();
        if let Some(chart) = self.charts.last() {
            for item in chart {
                let prod = &self.grammar.rules[item.rule as usize][item.prod as usize];
                if let Some(&GbnfSym::ByteRange(lo, hi)) = prod.get(item.dot as usize) {
                    mask.set_range(lo, hi);
                }
            }
        }
        mask
    }

    fn is_accepting(&self) -> bool {
        let Some(chart) = self.charts.last() else {
            return false;
        };
        chart.iter().any(|item| {
            item.rule == self.grammar.root_rule
                && item.origin == 0
                && item.dot as usize == self.grammar.rules[item.rule as usize][item.prod as usize].len()
        })
    }

    fn step_byte(&mut self, b: u8) -> bool {
        let Some(prev) = self.charts.last() else {
            return false;
        };
        let mut next = Vec::new();
        for &item in prev {
            let prod = &self.grammar.rules[item.rule as usize][item.prod as usize];
            if let Some(&GbnfSym::ByteRange(lo, hi)) = prod.get(item.dot as usize)
                && (lo..=hi).contains(&b)
            {
                let shifted = EarleyItem {
                    dot: item.dot + 1,
                    ..item
                };
                if !next.contains(&shifted) {
                    next.push(shifted);
                }
            }
        }
        if next.is_empty() {
            return false;
        }
        let next_pos = self.charts.len() as u32;
        Self::close_chart(&self.grammar, &self.charts, next_pos, &mut next);
        self.charts.push(next);
        true
    }

    fn rollback_to_byte(&mut self, byte_depth: usize) {
        self.charts.truncate(byte_depth + 1);
    }

    fn forced_literal_bytes(&mut self) -> Vec<u8> {
        let saved_depth = self.charts.len() - 1;
        let mut out = Vec::new();
        for _ in 0..MAX_FORCED_RUN_BYTES {
            if self.is_accepting() {
                break;
            }
            let mask = self.allowed_mask();
            let (count, single) = mask.count_and_single();
            if count != 1 {
                break;
            }
            let b = single.unwrap();
            if self.step_byte(b) {
                out.push(b);
            } else {
                break;
            }
        }
        self.rollback_to_byte(saved_depth);
        out
    }
}

#[derive(Clone, Debug)]
enum CompiledPatternEngine {
    RegexDfa(RegexDfaEngine),
    GbnfEarley(GbnfEarleyEngine),
}

#[derive(Clone, Copy, Debug)]
struct PatternCheckpoint {
    byte_depth: u32,
    terminated: bool,
}

pub struct RegexGbnfAutomaton {
    trie: Arc<TokTrie>,
    engine: CompiledPatternEngine,
    byte_depth: usize,
    token_depth: u32,
    terminated: bool,
    checkpoints: Vec<PatternCheckpoint>,
    bias_cache: BiasCache,
}

impl RegexGbnfAutomaton {
    pub fn from_regex(pattern: &str, trie: Arc<TokTrie>) -> Result<Self, VerifyError> {
        let engine = CompiledPatternEngine::RegexDfa(RegexDfaEngine::compile(pattern)?);
        let vocab_size = trie.vocab_size();
        Ok(Self {
            trie,
            engine,
            byte_depth: 0,
            token_depth: 0,
            terminated: false,
            checkpoints: vec![PatternCheckpoint {
                byte_depth: 0,
                terminated: false,
            }],
            bias_cache: BiasCache::new(vocab_size),
        })
    }

    pub fn from_gbnf(grammar: &str, trie: Arc<TokTrie>) -> Result<Self, VerifyError> {
        let engine = CompiledPatternEngine::GbnfEarley(GbnfEarleyEngine::compile(grammar)?);
        let vocab_size = trie.vocab_size();
        Ok(Self {
            trie,
            engine,
            byte_depth: 0,
            token_depth: 0,
            terminated: false,
            checkpoints: vec![PatternCheckpoint {
                byte_depth: 0,
                terminated: false,
            }],
            bias_cache: BiasCache::new(vocab_size),
        })
    }

    fn step_byte(&mut self, b: u8) -> bool {
        let ok = match &mut self.engine {
            CompiledPatternEngine::RegexDfa(dfa) => dfa.step_byte(b),
            CompiledPatternEngine::GbnfEarley(earley) => earley.step_byte(b),
        };
        if ok {
            self.byte_depth += 1;
        }
        ok
    }

    fn rollback_to_byte(&mut self, target_depth: usize) {
        match &mut self.engine {
            CompiledPatternEngine::RegexDfa(dfa) => dfa.rollback_to_byte(target_depth),
            CompiledPatternEngine::GbnfEarley(earley) => earley.rollback_to_byte(target_depth),
        }
        self.byte_depth = target_depth;
    }

    fn rollback_state_only(&mut self, state: StateId) -> Result<(), VerifyError> {
        let cur = self.snapshot();
        let idx = state.token_depth as usize;
        let Some(&ckpt) = self.checkpoints.get(idx) else {
            return Err(VerifyError::InvalidRollback {
                current: cur,
                target: state,
            });
        };
        if ckpt.byte_depth != state.byte_depth {
            return Err(VerifyError::InvalidRollback {
                current: cur,
                target: state,
            });
        }
        self.rollback_to_byte(ckpt.byte_depth as usize);
        self.checkpoints.truncate(idx + 1);
        self.token_depth = state.token_depth;
        self.terminated = ckpt.terminated;
        Ok(())
    }

    pub fn forced_literal_bytes(&mut self) -> Vec<u8> {
        if self.terminated {
            return Vec::new();
        }
        match &mut self.engine {
            CompiledPatternEngine::RegexDfa(dfa) => dfa.forced_literal_bytes(),
            CompiledPatternEngine::GbnfEarley(earley) => earley.forced_literal_bytes(),
        }
    }

    fn current_allowed_mask(&mut self) -> ByteMask256 {
        match &mut self.engine {
            CompiledPatternEngine::RegexDfa(dfa) => {
                let s = dfa.current_state();
                let mut mask = ByteMask256::empty();
                if s != DFA_DEAD {
                    dfa.ensure_expanded(s);
                    let st = &dfa.dfa[s as usize];
                    for (b, &next) in st.trans.iter().enumerate() {
                        if next != DFA_DEAD {
                            mask.set(b as u8);
                        }
                    }
                }
                mask
            }
            CompiledPatternEngine::GbnfEarley(earley) => earley.allowed_mask(),
        }
    }

    fn fill_bitmask_raw(&mut self, out: &mut TokenBitmask) {
        out.clear();
        if self.terminated {
            return;
        }
        if self.is_accepting() {
            for &eos in self.trie.eos_tokens() {
                out.allow_token(eos);
            }
        }

        let forced_bytes = self.forced_literal_bytes();
        let trie = Arc::clone(&self.trie);
        let nodes = trie.nodes();
        let total = nodes.len();
        let base_depth = self.byte_depth;
        let mut branch_ends: Vec<(usize, usize, ByteMask256)> = Vec::with_capacity(64);
        let mut cur_mask = self.current_allowed_mask();
        let mut idx = 1usize;

        while idx < total {
            while let Some(&(end_idx, saved_depth, saved_mask)) = branch_ends.last() {
                if idx >= end_idx {
                    branch_ends.pop();
                    self.rollback_to_byte(saved_depth);
                    cur_mask = saved_mask;
                } else {
                    break;
                }
            }
            let node = nodes[idx];
            let byte = node.byte();
            let subtree_end = idx + node.subtree_size();
            let rel_depth = self.byte_depth - base_depth;
            let forced_match = rel_depth >= forced_bytes.len() || byte == forced_bytes[rel_depth];

            if forced_match && cur_mask.contains(byte) && self.step_byte(byte) {
                trie.allow_node_tokens(node.token_id(), out);
                if idx + 1 < subtree_end {
                    let prev_depth = self.byte_depth - 1;
                    branch_ends.push((subtree_end, prev_depth, cur_mask));
                    cur_mask = self.current_allowed_mask();
                    idx += 1;
                } else {
                    self.rollback_to_byte(self.byte_depth - 1);
                    idx = subtree_end;
                }
            } else {
                idx = subtree_end;
            }
        }
        while let Some((_, saved_depth, _)) = branch_ends.pop() {
            self.rollback_to_byte(saved_depth);
        }
    }

    fn accept_token_no_cache_clear(&mut self, tok: u32) -> Result<bool, VerifyError> {
        if tok as usize >= self.trie.vocab_size() {
            return Err(VerifyError::InvalidToken(tok));
        }
        if self.terminated {
            return Ok(false);
        }
        if self.trie.is_eos(tok) {
            if !self.is_accepting() {
                return Ok(false);
            }
            self.terminated = true;
            self.token_depth += 1;
            self.checkpoints.push(PatternCheckpoint {
                byte_depth: self.byte_depth as u32,
                terminated: true,
            });
            return Ok(true);
        }

        let trie = Arc::clone(&self.trie);
        let bytes = trie.token_bytes(tok)?;
        let saved_depth = self.byte_depth;
        for &b in bytes {
            if !self.step_byte(b) {
                self.rollback_to_byte(saved_depth);
                return Ok(false);
            }
        }
        self.token_depth += 1;
        self.checkpoints.push(PatternCheckpoint {
            byte_depth: self.byte_depth as u32,
            terminated: false,
        });
        Ok(true)
    }
}

impl LockstepAutomaton for RegexGbnfAutomaton {
    fn snapshot(&self) -> StateId {
        StateId {
            token_depth: self.token_depth,
            byte_depth: self.byte_depth as u32,
        }
    }

    fn rollback_to(&mut self, state: StateId) -> Result<(), VerifyError> {
        self.rollback_state_only(state)?;
        self.bias_cache.clear();
        Ok(())
    }

    fn compute_mask_into(&mut self, out: &mut TokenBitmask) -> Result<MaskResult<'_>, VerifyError> {
        if out.vocab_size() != self.trie.vocab_size() {
            return Err(VerifyError::TrieBuild(format!(
                "bitmask vocab mismatch: expected {}, got {}",
                self.trie.vocab_size(),
                out.vocab_size()
            )));
        }
        if self.bias_cache.valid {
            out.copy_from(&self.bias_cache.bitmask)?;
            return Ok(self.bias_cache.as_result());
        }
        if self.terminated {
            out.clear();
            self.bias_cache.bitmask.clear();
            self.bias_cache.kind = CachedMaskKind::Terminated;
            self.bias_cache.valid = true;
            return Ok(MaskResult::Terminated);
        }

        self.fill_bitmask_raw(out);
        let allowed_count = out.count_allowed();
        let vocab_size = self.trie.vocab_size();

        if vocab_size > 0 && allowed_count == vocab_size {
            self.bias_cache.bitmask.copy_from(out)?;
            self.bias_cache.kind = CachedMaskKind::AllAllowed;
            self.bias_cache.valid = true;
            return Ok(MaskResult::AllAllowed);
        }

        if allowed_count == 1 {
            let first_tok = out.first_allowed().expect("count_allowed == 1");
            self.bias_cache.bitmask.copy_from(out)?;
            self.bias_cache.forced_tokens.clear();
            self.bias_cache.forced_tokens.push(first_tok);

            let saved = self.snapshot();
            let mut probe = TokenBitmask::new(vocab_size);
            if self.accept_token_no_cache_clear(first_tok)? {
                for _ in 1..MAX_FORCED_TOKENS {
                    if self.terminated {
                        break;
                    }
                    self.fill_bitmask_raw(&mut probe);
                    if probe.count_allowed() != 1 {
                        break;
                    }
                    let next_tok = probe.first_allowed().expect("count_allowed == 1");
                    if !self.accept_token_no_cache_clear(next_tok)? {
                        break;
                    }
                    self.bias_cache.forced_tokens.push(next_tok);
                }
            }
            self.rollback_state_only(saved)?;
            self.bias_cache.kind = CachedMaskKind::ForcedTokens;
            self.bias_cache.valid = true;
            return Ok(MaskResult::ForcedTokens(&self.bias_cache.forced_tokens));
        }

        self.bias_cache.bitmask.copy_from(out)?;
        self.bias_cache.kind = CachedMaskKind::Bitmask;
        self.bias_cache.valid = true;
        Ok(MaskResult::Bitmask(self.bias_cache.bitmask.words()))
    }

    fn try_accept_token(&mut self, tok: u32) -> Result<bool, VerifyError> {
        let accepted = self.accept_token_no_cache_clear(tok)?;
        if accepted {
            self.bias_cache.clear();
        }
        Ok(accepted)
    }

    fn verify_draft_block(
        &mut self,
        draft: &[u32],
        mask_rows: &mut [TokenBitmask],
    ) -> Result<usize, VerifyError> {
        if mask_rows.len() < draft.len() {
            return Err(VerifyError::TrieBuild(format!(
                "mask_rows len {} < draft len {}",
                mask_rows.len(),
                draft.len()
            )));
        }
        let mut accepted = 0usize;
        for (i, &tok) in draft.iter().enumerate() {
            if tok as usize >= self.trie.vocab_size() {
                return Err(VerifyError::InvalidToken(tok));
            }
            let mask_res = self.compute_mask_into(&mut mask_rows[i])?;
            let allowed = match mask_res {
                MaskResult::Terminated => false,
                MaskResult::AllAllowed => true,
                MaskResult::ForcedTokens(ff) => ff.first().copied() == Some(tok),
                MaskResult::Bitmask(_) => mask_rows[i].is_allowed(tok),
            };
            if !allowed {
                break;
            }
            if !self.try_accept_token(tok)? {
                break;
            }
            accepted += 1;
        }
        Ok(accepted)
    }

    fn is_accepting(&self) -> bool {
        if self.terminated {
            return true;
        }
        match &self.engine {
            CompiledPatternEngine::RegexDfa(dfa) => dfa.is_accepting(),
            CompiledPatternEngine::GbnfEarley(earley) => earley.is_accepting(),
        }
    }
}
