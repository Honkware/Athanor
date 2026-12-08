use athanor_ir::IrError;
use athanor_ir::model::{DType, GgufMetaValue, ModelConfig};
use athanor_ir::quant::WeightFormat;
use memmap2::Mmap;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::ops::Deref;
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

pub const GGUF_MAGIC: u32 = 0x4655_4747;
pub const MAX_TENSORS: u64 = 262_144;
pub const MAX_KV: u64 = 65_536;
pub const MAX_STRING: u64 = 64 << 20;
pub const MAX_ARRAY: u64 = 16_777_216;
pub const MAX_ARRAY_DEPTH: usize = 4;
pub const MAX_DIMS: u32 = 8;
pub const MAX_SPLITS: usize = 2048;
pub const DEFAULT_GGUF_ALIGNMENT: usize = 32;
const MAX_SAFETENSORS_HEADER: usize = 100 << 20;
const MAX_GGUF_ALIGNMENT: usize = 1 << 20;

#[derive(Debug, Error)]
pub enum QuantError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ir error: {0}")]
    Ir(#[from] IrError),
    #[error("invalid checkpoint header: {0}")]
    InvalidHeader(String),
    #[error("security cap exceeded: {0}")]
    SecurityCapExceeded(String),
    #[error("duplicate tensor {0:?}")]
    DuplicateTensor(String),
    #[error("missing tensor {0:?}")]
    MissingTensor(String),
    #[error("invalid dtype: {0}")]
    InvalidDType(String),
    #[error("invalid shape: {0}")]
    InvalidShape(String),
    #[error("invalid UE4M3 scale byte 0x{0:02x}")]
    InvalidScale(u8),
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),
    #[error("out of bounds: {0}")]
    OutOfBounds(String),
    #[error("invalid vocab trim: {0}")]
    InvalidVocabTrim(String),
    #[error("codec error: {0}")]
    CodecError(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileByteRange {
    pub file_index: usize,
    pub offset: u64,
    pub len: u64,
}

#[allow(non_camel_case_types)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_XS = 23,
    BF16 = 30,
    NVFP4 = 40,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, QuantError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            6 => Ok(Self::Q5_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            23 => Ok(Self::IQ4_XS),
            30 => Ok(Self::BF16),
            40 => Ok(Self::NVFP4),
            other => Err(QuantError::InvalidDType(format!("unknown ggml_type {other}"))),
        }
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q5_0 | Self::Q8_0 => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::IQ4_XS => 256,
            Self::NVFP4 => 64,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q5_0 => 22,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ4_XS => 136,
            Self::NVFP4 => 36,
        }
    }

    pub const fn to_weight_format(self) -> WeightFormat {
        match self {
            Self::F32 => WeightFormat::F32,
            Self::F16 => WeightFormat::F16,
            Self::BF16 => WeightFormat::Bf16,
            Self::Q4_0 => WeightFormat::Q4_0,
            Self::Q5_0 => WeightFormat::Q5_0,
            Self::Q8_0 => WeightFormat::Q8_0,
            Self::Q4_K => WeightFormat::Q4K,
            Self::Q5_K => WeightFormat::Q5K,
            Self::Q6_K => WeightFormat::Q6K,
            Self::IQ4_XS => WeightFormat::Iq4Xs,
            Self::NVFP4 => WeightFormat::Nvfp4Gguf,
        }
    }

    pub fn byte_len(self, shape: &[u64]) -> Result<u64, QuantError> {
        if shape.is_empty() {
            return Err(QuantError::InvalidShape("empty tensor shape".into()));
        }
        let blk_elems = self.block_elems() as u64;
        if shape[0] == 0 || !shape[0].is_multiple_of(blk_elems) {
            return Err(QuantError::InvalidShape(format!(
                "inner dimension {} is not divisible by block size {blk_elems}",
                shape[0]
            )));
        }
        let mut total_elems: u64 = 1;
        for &d in shape {
            if d == 0 {
                return Err(QuantError::InvalidShape("zero dimension in tensor shape".into()));
            }
            total_elems = total_elems
                .checked_mul(d)
                .ok_or_else(|| QuantError::InvalidShape("tensor element count overflow".into()))?;
        }
        let n_blocks = total_elems / blk_elems;
        n_blocks
            .checked_mul(self.block_bytes() as u64)
            .ok_or_else(|| QuantError::InvalidShape("tensor byte length overflow".into()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<u64>,
    pub format: WeightFormat,
    pub dtype: Option<DType>,
    pub ggml_type: Option<GgmlType>,
    pub range: FileByteRange,
}

impl TensorMeta {
    pub fn num_elements(&self) -> Result<u64, QuantError> {
        if self.shape.is_empty() {
            return Err(QuantError::InvalidShape("empty tensor shape".into()));
        }
        let mut total: u64 = 1;
        for &d in &self.shape {
            total = total
                .checked_mul(d)
                .ok_or_else(|| QuantError::InvalidShape("element count overflow".into()))?;
        }
        Ok(total)
    }
}

/// Zero-copy tensor storage abstraction over mapped checkpoint files.
pub trait TensorSource: Send + Sync {
    fn model_config(&self) -> Option<&ModelConfig>;
    fn tensor_names(&self) -> Vec<&str>;
    fn tensor_meta(&self, name: &str) -> Option<&TensorMeta>;
    fn tensor_bytes(&self, name: &str) -> Result<&[u8], QuantError>;
}

enum ByteBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Deref for ByteBacking {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

pub struct SafetensorsArchive {
    shards: Vec<Mmap>,
    shard_paths: Vec<PathBuf>,
    tensors: HashMap<String, TensorMeta>,
    metadata: HashMap<String, String>,
    config: Option<ModelConfig>,
}

impl SafetensorsArchive {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, QuantError> {
        let path = path.as_ref();
        if path.is_dir() {
            let config = load_optional_hf_config(path)?;
            let idx_path = path.join("model.safetensors.index.json");
            if idx_path.is_file() {
                return Self::open_index(&idx_path, config);
            }
            let single = path.join("model.safetensors");
            if single.is_file() {
                return Self::open_single(&single, config);
            }
            let mut found_index = None;
            let mut found_st = Vec::new();
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                let p = entry.path();
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    if name.ends_with(".safetensors.index.json") {
                        found_index = Some(p);
                        break;
                    }
                    if name.ends_with(".safetensors") {
                        found_st.push(p);
                    }
                }
            }
            if let Some(idx) = found_index {
                return Self::open_index(&idx, config);
            }
            if found_st.len() == 1 {
                return Self::open_single(&found_st[0], config);
            }
            return Err(QuantError::InvalidHeader(format!(
                "no safetensors checkpoint found in {}",
                path.display()
            )));
        }

        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let config = load_optional_hf_config(parent)?;
        if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.ends_with(".index.json"))
        {
            Self::open_index(path, config)
        } else {
            Self::open_single(path, config)
        }
    }

    fn open_single(path: &Path, config: Option<ModelConfig>) -> Result<Self, QuantError> {
        let file = File::open(path)?;
        // SAFETY: checkpoint shard is opened read-only and stays immutable while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        parse_safetensors_shard(&mmap, 0, &mut tensors, &mut metadata)?;
        Ok(Self {
            shards: vec![mmap],
            shard_paths: vec![path.to_path_buf()],
            tensors,
            metadata,
            config,
        })
    }

    fn open_index(index_path: &Path, config: Option<ModelConfig>) -> Result<Self, QuantError> {
        let raw = fs::read_to_string(index_path)?;
        let root: Value = serde_json::from_str(&raw)?;
        let weight_map = root
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| QuantError::InvalidHeader("missing weight_map in index.json".into()))?;
        let base_dir = index_path.parent().unwrap_or_else(|| Path::new("."));

        let mut shard_names = Vec::<String>::new();
        let mut shard_to_idx = HashMap::<String, usize>::new();
        for shard_val in weight_map.values() {
            let shard_rel = shard_val.as_str().ok_or_else(|| {
                QuantError::InvalidHeader("non-string shard path in weight_map".into())
            })?;
            validate_safe_rel_path(shard_rel)?;
            if !shard_to_idx.contains_key(shard_rel) {
                let idx = shard_names.len();
                shard_names.push(shard_rel.to_string());
                shard_to_idx.insert(shard_rel.to_string(), idx);
            }
        }

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut shard_tensors = HashMap::new();
        let mut metadata = HashMap::new();
        for (file_idx, rel) in shard_names.iter().enumerate() {
            let shard_path = base_dir.join(rel);
            let file = File::open(&shard_path)?;
            // SAFETY: checkpoint shard is opened read-only and stays immutable while mapped.
            let mmap = unsafe { Mmap::map(&file)? };
            parse_safetensors_shard(&mmap, file_idx, &mut shard_tensors, &mut metadata)?;
            shards.push(mmap);
            shard_paths.push(shard_path);
        }

        let mut tensors = HashMap::with_capacity(weight_map.len());
        for (tensor_name, shard_val) in weight_map {
            let rel = shard_val.as_str().ok_or_else(|| {
                QuantError::InvalidHeader("non-string shard path in weight_map".into())
            })?;
            let expected_idx = shard_to_idx[rel];
            let meta = shard_tensors.remove(tensor_name).ok_or_else(|| {
                QuantError::MissingTensor(format!("{tensor_name} listed in index but missing in {rel}"))
            })?;
            if meta.range.file_index != expected_idx {
                return Err(QuantError::DuplicateTensor(tensor_name.clone()));
            }
            tensors.insert(tensor_name.clone(), meta);
        }

        Ok(Self {
            shards,
            shard_paths,
            tensors,
            metadata,
            config,
        })
    }

    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn shard_path(&self, file_index: usize) -> Option<&Path> {
        self.shard_paths.get(file_index).map(PathBuf::as_path)
    }
}

impl TensorSource for SafetensorsArchive {
    fn model_config(&self) -> Option<&ModelConfig> {
        self.config.as_ref()
    }

    fn tensor_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], QuantError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| QuantError::MissingTensor(name.to_string()))?;
        let shard = self
            .shards
            .get(meta.range.file_index)
            .ok_or_else(|| QuantError::OutOfBounds("invalid shard index".into()))?;
        let start = usize::try_from(meta.range.offset)
            .map_err(|_| QuantError::OutOfBounds("tensor offset overflows usize".into()))?;
        let len = usize::try_from(meta.range.len)
            .map_err(|_| QuantError::OutOfBounds("tensor len overflows usize".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| QuantError::OutOfBounds("tensor end overflows usize".into()))?;
        shard
            .get(start..end)
            .ok_or_else(|| QuantError::OutOfBounds(format!("tensor {name} out of shard bounds")))
    }
}

pub fn write_safetensors_file(
    path: &Path,
    tensors: &[(&str, DType, &[u64], &[u8])],
    metadata: Option<&HashMap<String, String>>,
) -> Result<(), QuantError> {
    let mut header_map = serde_json::Map::new();
    if let Some(meta) = metadata {
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in meta {
            meta_obj.insert(k.clone(), Value::String(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), Value::Object(meta_obj));
    }

    let mut seen = HashSet::with_capacity(tensors.len());
    let mut cursor: u64 = 0;
    for &(name, dtype, shape, data) in tensors {
        if !seen.insert(name) {
            return Err(QuantError::DuplicateTensor(name.to_string()));
        }
        let expected = safetensors_byte_len(dtype, shape)?;
        if data.len() as u64 != expected {
            return Err(QuantError::InvalidShape(format!(
                "tensor {name} byte len {} != expected {expected}",
                data.len()
            )));
        }
        let end = cursor
            .checked_add(expected)
            .ok_or_else(|| QuantError::OutOfBounds("safetensors payload overflow".into()))?;
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), Value::String(dtype_to_st_str(dtype).into()));
        entry.insert(
            "shape".into(),
            Value::Array(shape.iter().map(|&d| Value::Number(d.into())).collect()),
        );
        entry.insert(
            "data_offsets".into(),
            Value::Array(vec![Value::Number(cursor.into()), Value::Number(end.into())]),
        );
        header_map.insert(name.to_string(), Value::Object(entry));
        cursor = end;
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    let mut file = File::create(path)?;
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    file.write_all(&header_bytes)?;
    for &(_, _, _, data) in tensors {
        file.write_all(data)?;
    }
    file.flush()?;
    Ok(())
}

pub struct GgufArchive {
    shards: Vec<ByteBacking>,
    kv: HashMap<String, GgufMetaValue>,
    string_arrays: HashMap<String, Vec<String>>,
    tensors: HashMap<String, TensorMeta>,
    alignment: usize,
    config: Option<ModelConfig>,
}

impl GgufArchive {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, QuantError> {
        let path = path.as_ref();
        let file = File::open(path)?;
        // SAFETY: GGUF file is opened read-only and stays immutable while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        let parsed = parse_gguf_shard(&mmap, 0)?;

        let split_count = parsed
            .kv
            .get("split.count")
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(1) as usize;
        if split_count == 0 || split_count > MAX_SPLITS {
            return Err(QuantError::SecurityCapExceeded(format!(
                "gguf split.count {split_count} outside 1..={MAX_SPLITS}"
            )));
        }
        if split_count == 1 {
            let mut config = ModelConfig::from_gguf_kv(&parsed.kv).ok();
            reconcile_gguf_config(&mut config, &parsed.tensors);
            return Ok(Self {
                shards: vec![ByteBacking::Mmap(mmap)],
                kv: parsed.kv,
                string_arrays: parsed.string_arrays,
                tensors: parsed.tensors,
                alignment: parsed.alignment,
                config,
            });
        }

        let split_paths = discover_gguf_splits(path, split_count)?;
        Self::open_splits(&split_paths)
    }

    pub fn open_splits(paths: &[impl AsRef<Path>]) -> Result<Self, QuantError> {
        if paths.is_empty() || paths.len() > MAX_SPLITS {
            return Err(QuantError::SecurityCapExceeded(format!(
                "split shard count {} outside 1..={MAX_SPLITS}",
                paths.len()
            )));
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut kv = HashMap::new();
        let mut string_arrays = HashMap::new();
        let mut tensors = HashMap::new();
        let mut alignment = DEFAULT_GGUF_ALIGNMENT;

        for (file_idx, p) in paths.iter().enumerate() {
            let file = File::open(p.as_ref())?;
            // SAFETY: GGUF split shard is opened read-only and stays immutable while mapped.
            let mmap = unsafe { Mmap::map(&file)? };
            let parsed = parse_gguf_shard(&mmap, file_idx)?;
            if file_idx == 0 {
                kv = parsed.kv;
                string_arrays = parsed.string_arrays;
                alignment = parsed.alignment;
            } else {
                for (k, v) in parsed.kv {
                    kv.entry(k).or_insert(v);
                }
                for (k, v) in parsed.string_arrays {
                    string_arrays.entry(k).or_insert(v);
                }
            }
            for (name, meta) in parsed.tensors {
                if tensors.contains_key(&name) {
                    return Err(QuantError::DuplicateTensor(name));
                }
                tensors.insert(name, meta);
            }
            shards.push(ByteBacking::Mmap(mmap));
        }

        let mut config = ModelConfig::from_gguf_kv(&kv).ok();
        reconcile_gguf_config(&mut config, &tensors);
        Ok(Self {
            shards,
            kv,
            string_arrays,
            tensors,
            alignment,
            config,
        })
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, QuantError> {
        let parsed = parse_gguf_shard(&bytes, 0)?;
        let split_count = parsed
            .kv
            .get("split.count")
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(1) as usize;
        if split_count == 0 || split_count > MAX_SPLITS {
            return Err(QuantError::SecurityCapExceeded(format!(
                "gguf split.count {split_count} outside 1..={MAX_SPLITS}"
            )));
        }
        let mut config = ModelConfig::from_gguf_kv(&parsed.kv).ok();
        reconcile_gguf_config(&mut config, &parsed.tensors);
        Ok(Self {
            shards: vec![ByteBacking::Owned(bytes)],
            kv: parsed.kv,
            string_arrays: parsed.string_arrays,
            tensors: parsed.tensors,
            alignment: parsed.alignment,
            config,
        })
    }

    pub fn kv_metadata(&self) -> &HashMap<String, GgufMetaValue> {
        &self.kv
    }

    pub fn kv_string_array(&self, key: &str) -> Option<&[String]> {
        self.string_arrays.get(key).map(Vec::as_slice)
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
}

impl TensorSource for GgufArchive {
    fn model_config(&self) -> Option<&ModelConfig> {
        self.config.as_ref()
    }

    fn tensor_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], QuantError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| QuantError::MissingTensor(name.to_string()))?;
        let shard = self
            .shards
            .get(meta.range.file_index)
            .ok_or_else(|| QuantError::OutOfBounds("invalid GGUF shard index".into()))?;
        let start = usize::try_from(meta.range.offset)
            .map_err(|_| QuantError::OutOfBounds("tensor offset overflows usize".into()))?;
        let len = usize::try_from(meta.range.len)
            .map_err(|_| QuantError::OutOfBounds("tensor len overflows usize".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| QuantError::OutOfBounds("tensor end overflows usize".into()))?;
        shard
            .get(start..end)
            .ok_or_else(|| QuantError::OutOfBounds(format!("tensor {name} out of GGUF bounds")))
    }
}

pub fn write_gguf_file(
    path: &Path,
    kv: &[(&str, GgufMetaValue)],
    tensors: &[(&str, GgmlType, &[u64], &[u8])],
) -> Result<(), QuantError> {
    write_gguf_file_with_arrays(path, kv, &[], tensors)
}

pub fn write_gguf_file_with_arrays(
    path: &Path,
    kv: &[(&str, GgufMetaValue)],
    str_arrays: &[(&str, &[&str])],
    tensors: &[(&str, GgmlType, &[u64], &[u8])],
) -> Result<(), QuantError> {
    let alignment = kv
        .iter()
        .find(|(k, _)| *k == "general.alignment")
        .and_then(|(_, v)| v.as_u32())
        .unwrap_or(DEFAULT_GGUF_ALIGNMENT as u32) as usize;
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_GGUF_ALIGNMENT {
        return Err(QuantError::InvalidHeader(format!(
            "gguf alignment {alignment} must be power of two"
        )));
    }

    let mut seen = HashSet::with_capacity(tensors.len());
    for &(name, _, _, _) in tensors {
        if !seen.insert(name) {
            return Err(QuantError::DuplicateTensor(name.to_string()));
        }
    }

    let total_kv = kv.len() + str_arrays.len();
    let mut buf = Vec::<u8>::with_capacity(4096);
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(total_kv as u64).to_le_bytes());

    for (key, val) in kv {
        push_gguf_str(&mut buf, key);
        match val {
            GgufMetaValue::U32(v) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::I32(v) => {
                buf.extend_from_slice(&5u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::F32(v) => {
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::Bool(b) => {
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.push(u8::from(*b));
            }
            GgufMetaValue::String(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(&mut buf, s);
            }
            GgufMetaValue::U64(v) => {
                buf.extend_from_slice(&10u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::I64(v) => {
                buf.extend_from_slice(&11u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::F64(v) => {
                buf.extend_from_slice(&12u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::ArrayLen(n) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&(*n as u64).to_le_bytes());
                for i in 0..*n {
                    buf.extend_from_slice(&i.to_le_bytes());
                }
            }
        }
    }

    for &(key, items) in str_arrays {
        push_gguf_str(&mut buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &item in items {
            push_gguf_str(&mut buf, item);
        }
    }

    let mut rel_offset: u64 = 0;
    for &(name, ty, shape, data) in tensors {
        let expected = ty.byte_len(shape)?;
        if data.len() as u64 != expected {
            return Err(QuantError::InvalidShape(format!(
                "tensor {name} byte len {} != expected {expected}",
                data.len()
            )));
        }
        if shape.len() > MAX_DIMS as usize {
            return Err(QuantError::SecurityCapExceeded("gguf dims > MAX_DIMS".into()));
        }
        push_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(ty as u32).to_le_bytes());
        buf.extend_from_slice(&rel_offset.to_le_bytes());
        let padded_len = align_up_u64(expected, alignment as u64)?;
        rel_offset = rel_offset
            .checked_add(padded_len)
            .ok_or_else(|| QuantError::OutOfBounds("gguf data offset overflow".into()))?;
    }

    while !buf.len().is_multiple_of(alignment) {
        buf.push(0);
    }

    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    for &(_, _, _, data) in tensors {
        file.write_all(data)?;
        let rem = data.len() % alignment;
        if rem != 0 {
            let pad = vec![0u8; alignment - rem];
            file.write_all(&pad)?;
        }
    }
    file.flush()?;
    Ok(())
}

fn load_optional_hf_config(dir: &Path) -> Result<Option<ModelConfig>, QuantError> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&cfg_path)?;
    Ok(Some(ModelConfig::from_hf_config_json(&raw)?))
}

fn reconcile_gguf_config(
    config: &mut Option<ModelConfig>,
    tensors: &HashMap<String, TensorMeta>,
) {
    let Some(cfg) = config.as_mut() else {
        return;
    };
    for name in ["token_embd.weight", "tok_embd.weight", "output.weight"] {
        if let Some(meta) = tensors.get(name)
            && meta.shape.len() == 2
            && let Ok(vocab_rows) = u32::try_from(meta.shape[1])
            && vocab_rows > cfg.vocab_size
        {
            cfg.vocab_size = vocab_rows;
        }
    }
}

fn validate_safe_rel_path(rel: &str) -> Result<(), QuantError> {
    if rel.is_empty() {
        return Err(QuantError::InvalidHeader("empty shard path".into()));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(QuantError::InvalidHeader(format!(
            "absolute shard path rejected: {rel}"
        )));
    }
    for comp in p.components() {
        if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
            return Err(QuantError::InvalidHeader(format!(
                "unsafe shard path rejected: {rel}"
            )));
        }
    }
    Ok(())
}

fn dtype_from_st_str(s: &str) -> Result<(DType, WeightFormat), QuantError> {
    match s {
        "F32" => Ok((DType::F32, WeightFormat::F32)),
        "F16" => Ok((DType::F16, WeightFormat::F16)),
        "BF16" => Ok((DType::Bf16, WeightFormat::Bf16)),
        "F8_E4M3" => Ok((DType::F8E4m3, WeightFormat::Bf16)),
        "U8" => Ok((DType::U8, WeightFormat::Bf16)),
        "I8" => Ok((DType::I8, WeightFormat::Bf16)),
        "I32" => Ok((DType::I32, WeightFormat::Bf16)),
        "I64" => Ok((DType::I64, WeightFormat::Bf16)),
        "U32" => Ok((DType::U32, WeightFormat::Bf16)),
        other => Err(QuantError::InvalidDType(format!("unsupported safetensors dtype {other}"))),
    }
}

fn dtype_to_st_str(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::Bf16 => "BF16",
        DType::F8E4m3 => "F8_E4M3",
        DType::U8 => "U8",
        DType::I8 => "I8",
        DType::I32 => "I32",
        DType::I64 => "I64",
        DType::U32 => "U32",
    }
}

fn safetensors_byte_len(dtype: DType, shape: &[u64]) -> Result<u64, QuantError> {
    let mut elems: u64 = 1;
    for &d in shape {
        elems = elems
            .checked_mul(d)
            .ok_or_else(|| QuantError::InvalidShape("safetensors shape overflow".into()))?;
    }
    elems
        .checked_mul(dtype.byte_size() as u64)
        .ok_or_else(|| QuantError::InvalidShape("safetensors byte size overflow".into()))
}

fn parse_safetensors_shard(
    bytes: &[u8],
    file_index: usize,
    tensors: &mut HashMap<String, TensorMeta>,
    metadata: &mut HashMap<String, String>,
) -> Result<(), QuantError> {
    if bytes.len() < 8 {
        return Err(QuantError::InvalidHeader("safetensors file shorter than 8 bytes".into()));
    }
    let header_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| QuantError::SecurityCapExceeded("safetensors header length overflow".into()))?;
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER {
        return Err(QuantError::SecurityCapExceeded(format!(
            "safetensors header length {header_len} exceeds limit"
        )));
    }
    let data_base = 8usize
        .checked_add(header_len)
        .ok_or_else(|| QuantError::OutOfBounds("safetensors header overflow".into()))?;
    if data_base > bytes.len() {
        return Err(QuantError::OutOfBounds("safetensors header truncated".into()));
    }

    let root: Value = serde_json::from_slice(&bytes[8..data_base])?;
    let obj = root
        .as_object()
        .ok_or_else(|| QuantError::InvalidHeader("safetensors header is not a JSON object".into()))?;

    for (name, entry) in obj {
        if name == "__metadata__" {
            if let Some(meta_obj) = entry.as_object() {
                for (k, v) in meta_obj {
                    if let Some(s) = v.as_str() {
                        metadata.insert(k.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        if tensors.contains_key(name) {
            return Err(QuantError::DuplicateTensor(name.clone()));
        }
        let info = entry.as_object().ok_or_else(|| {
            QuantError::InvalidHeader(format!("tensor {name} header entry is not an object"))
        })?;
        let dtype_str = info
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| QuantError::InvalidDType(format!("tensor {name} missing dtype")))?;
        let (dtype, format) = dtype_from_st_str(dtype_str)?;

        let shape_arr = info
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| QuantError::InvalidShape(format!("tensor {name} missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(d.as_u64().ok_or_else(|| {
                QuantError::InvalidShape(format!("tensor {name} has non-integer dim"))
            })?);
        }

        let offsets = info
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                QuantError::InvalidHeader(format!("tensor {name} missing 2-element data_offsets"))
            })?;
        let begin = offsets[0]
            .as_u64()
            .ok_or_else(|| QuantError::InvalidHeader(format!("tensor {name} bad start offset")))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| QuantError::InvalidHeader(format!("tensor {name} bad end offset")))?;
        if end < begin {
            return Err(QuantError::OutOfBounds(format!(
                "tensor {name} end offset {end} < begin {begin}"
            )));
        }
        let expected_len = safetensors_byte_len(dtype, &shape)?;
        let span = end - begin;
        if span != expected_len {
            return Err(QuantError::InvalidShape(format!(
                "tensor {name} offset span {span} != expected {expected_len}"
            )));
        }
        let abs_start = (data_base as u64)
            .checked_add(begin)
            .ok_or_else(|| QuantError::OutOfBounds("safetensors offset overflow".into()))?;
        let abs_end = (data_base as u64)
            .checked_add(end)
            .ok_or_else(|| QuantError::OutOfBounds("safetensors end overflow".into()))?;
        if abs_end > bytes.len() as u64 {
            return Err(QuantError::OutOfBounds(format!(
                "tensor {name} extends beyond file EOF"
            )));
        }

        tensors.insert(
            name.clone(),
            TensorMeta {
                name: name.clone(),
                shape,
                format,
                dtype: Some(dtype),
                ggml_type: None,
                range: FileByteRange {
                    file_index,
                    offset: abs_start,
                    len: span,
                },
            },
        );
    }
    Ok(())
}

struct ParsedGgufShard {
    kv: HashMap<String, GgufMetaValue>,
    string_arrays: HashMap<String, Vec<String>>,
    tensors: HashMap<String, TensorMeta>,
    alignment: usize,
}

struct BinCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], QuantError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| QuantError::OutOfBounds("cursor overflow".into()))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| QuantError::OutOfBounds("unexpected EOF in GGUF".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, QuantError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, QuantError> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, QuantError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, QuantError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String, QuantError> {
        let len_u64 = self.read_u64()?;
        if len_u64 > MAX_STRING {
            return Err(QuantError::SecurityCapExceeded(format!(
                "gguf string len {len_u64} > MAX_STRING {MAX_STRING}"
            )));
        }
        let len = usize::try_from(len_u64)
            .map_err(|_| QuantError::SecurityCapExceeded("gguf string len overflows usize".into()))?;
        if len > self.remaining() {
            return Err(QuantError::OutOfBounds(format!(
                "gguf string len {len} exceeds remaining {} bytes",
                self.remaining()
            )));
        }
        let raw = self.read_bytes(len)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|e| QuantError::InvalidHeader(format!("invalid UTF-8 in GGUF string: {e}")))
    }
}

fn gguf_type_min_bytes(ty: u32) -> Result<usize, QuantError> {
    match ty {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4 | 5 | 6 => Ok(4),
        8 => Ok(8),
        9 => Ok(12),
        10 | 11 | 12 => Ok(8),
        other => Err(QuantError::InvalidHeader(format!("unknown GGUF KV type {other}"))),
    }
}

fn read_gguf_kv_value(
    cur: &mut BinCursor<'_>,
    ty: u32,
    depth: usize,
    captured_strings: &mut Option<Vec<String>>,
) -> Result<GgufMetaValue, QuantError> {
    match ty {
        0 => Ok(GgufMetaValue::U32(cur.read_u8()? as u32)),
        1 => Ok(GgufMetaValue::I32((cur.read_u8()? as i8) as i32)),
        2 => Ok(GgufMetaValue::U32(cur.read_u16()? as u32)),
        3 => Ok(GgufMetaValue::I32(
            i16::from_le_bytes(cur.read_bytes(2)?.try_into().unwrap()) as i32,
        )),
        4 => Ok(GgufMetaValue::U32(cur.read_u32()?)),
        5 => Ok(GgufMetaValue::I32(i32::from_le_bytes(
            cur.read_bytes(4)?.try_into().unwrap(),
        ))),
        6 => Ok(GgufMetaValue::F32(f32::from_le_bytes(
            cur.read_bytes(4)?.try_into().unwrap(),
        ))),
        7 => {
            let b = cur.read_u8()?;
            if b > 1 {
                return Err(QuantError::InvalidHeader(format!("invalid GGUF bool byte {b}")));
            }
            Ok(GgufMetaValue::Bool(b == 1))
        }
        8 => Ok(GgufMetaValue::String(cur.read_string()?)),
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(QuantError::SecurityCapExceeded(format!(
                    "gguf array nesting depth exceeded {MAX_ARRAY_DEPTH}"
                )));
            }
            let elem_ty = cur.read_u32()?;
            let count_u64 = cur.read_u64()?;
            if count_u64 > MAX_ARRAY {
                return Err(QuantError::SecurityCapExceeded(format!(
                    "gguf array length {count_u64} > MAX_ARRAY {MAX_ARRAY}"
                )));
            }
            let min_elem = gguf_type_min_bytes(elem_ty)?;
            let count = usize::try_from(count_u64)
                .map_err(|_| QuantError::SecurityCapExceeded("gguf array count overflow".into()))?;
            let min_total = count
                .checked_mul(min_elem)
                .ok_or_else(|| QuantError::SecurityCapExceeded("gguf array byte estimate overflow".into()))?;
            if min_total > cur.remaining() {
                return Err(QuantError::OutOfBounds(format!(
                    "gguf array needs at least {min_total} bytes, only {} remain",
                    cur.remaining()
                )));
            }
            if elem_ty == 8 && depth == 0 {
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(cur.read_string()?);
                }
                *captured_strings = Some(items);
            } else {
                for _ in 0..count {
                    let mut nested = None;
                    let _val = read_gguf_kv_value(cur, elem_ty, depth + 1, &mut nested)?;
                }
            }
            Ok(GgufMetaValue::ArrayLen(
                u32::try_from(count_u64).unwrap_or(u32::MAX),
            ))
        }
        10 => Ok(GgufMetaValue::U64(cur.read_u64()?)),
        11 => Ok(GgufMetaValue::I64(i64::from_le_bytes(
            cur.read_bytes(8)?.try_into().unwrap(),
        ))),
        12 => Ok(GgufMetaValue::F64(f64::from_le_bytes(
            cur.read_bytes(8)?.try_into().unwrap(),
        ))),
        other => Err(QuantError::InvalidHeader(format!("unknown GGUF KV type {other}"))),
    }
}

fn parse_gguf_shard(bytes: &[u8], file_index: usize) -> Result<ParsedGgufShard, QuantError> {
    let mut cur = BinCursor { buf: bytes, pos: 0 };
    let magic = cur.read_u32()?;
    if magic != GGUF_MAGIC {
        return Err(QuantError::InvalidHeader(format!(
            "bad GGUF magic 0x{magic:08x}"
        )));
    }
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(QuantError::InvalidHeader(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let tensor_count_u64 = cur.read_u64()?;
    if tensor_count_u64 > MAX_TENSORS {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf tensor_count {tensor_count_u64} > MAX_TENSORS {MAX_TENSORS}"
        )));
    }
    let kv_count_u64 = cur.read_u64()?;
    if kv_count_u64 > MAX_KV {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf kv_count {kv_count_u64} > MAX_KV {MAX_KV}"
        )));
    }

    let kv_count = usize::try_from(kv_count_u64)
        .map_err(|_| QuantError::SecurityCapExceeded("gguf kv_count overflow".into()))?;
    let mut kv = HashMap::with_capacity(kv_count.min(4096));
    let mut string_arrays = HashMap::new();
    for _ in 0..kv_count {
        let key = cur.read_string()?;
        let val_ty = cur.read_u32()?;
        let mut cap_strings = None;
        let val = read_gguf_kv_value(&mut cur, val_ty, 0, &mut cap_strings)?;
        if let Some(arr) = cap_strings {
            string_arrays.insert(key.clone(), arr);
        }
        kv.insert(key, val);
    }

    let alignment_u32 = kv
        .get("general.alignment")
        .and_then(GgufMetaValue::as_u32)
        .unwrap_or(DEFAULT_GGUF_ALIGNMENT as u32);
    let alignment = alignment_u32 as usize;
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_GGUF_ALIGNMENT {
        return Err(QuantError::InvalidHeader(format!(
            "gguf general.alignment {alignment} must be a non-zero power of two <= {MAX_GGUF_ALIGNMENT}"
        )));
    }
    if let Some(sc) = kv.get("split.count").and_then(GgufMetaValue::as_u32)
        && (sc == 0 || sc as usize > MAX_SPLITS)
    {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf split.count {sc} outside 1..={MAX_SPLITS}"
        )));
    }

    let tensor_count = usize::try_from(tensor_count_u64)
        .map_err(|_| QuantError::SecurityCapExceeded("gguf tensor_count overflow".into()))?;
    let mut pending = Vec::with_capacity(tensor_count.min(4096));
    let mut seen_names = HashSet::with_capacity(tensor_count.min(4096));
    for _ in 0..tensor_count {
        let name = cur.read_string()?;
        if !seen_names.insert(name.clone()) {
            return Err(QuantError::DuplicateTensor(name));
        }
        let n_dims = cur.read_u32()?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(QuantError::SecurityCapExceeded(format!(
                "tensor {name} n_dims {n_dims} outside 1..={MAX_DIMS}"
            )));
        }
        let mut shape = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            shape.push(cur.read_u64()?);
        }
        let ggml_raw = cur.read_u32()?;
        let ggml_type = GgmlType::from_u32(ggml_raw)?;
        let rel_offset = cur.read_u64()?;
        let byte_len = ggml_type.byte_len(&shape)?;
        pending.push((name, shape, ggml_type, rel_offset, byte_len));
    }

    let data_start = align_up_u64(cur.pos as u64, alignment as u64)?;
    if data_start > bytes.len() as u64 {
        return Err(QuantError::OutOfBounds(format!(
            "gguf data section start {data_start} exceeds file length {}",
            bytes.len()
        )));
    }

    let mut tensors = HashMap::with_capacity(pending.len());
    for (name, shape, ggml_type, rel_offset, byte_len) in pending {
        let abs_offset = data_start
            .checked_add(rel_offset)
            .ok_or_else(|| QuantError::OutOfBounds("gguf tensor offset overflow".into()))?;
        let abs_end = abs_offset
            .checked_add(byte_len)
            .ok_or_else(|| QuantError::OutOfBounds("gguf tensor end overflow".into()))?;
        if abs_end > bytes.len() as u64 {
            return Err(QuantError::OutOfBounds(format!(
                "gguf tensor {name} range [{abs_offset}, {abs_end}) exceeds file len {}",
                bytes.len()
            )));
        }
        tensors.insert(
            name.clone(),
            TensorMeta {
                name,
                shape,
                format: ggml_type.to_weight_format(),
                dtype: None,
                ggml_type: Some(ggml_type),
                range: FileByteRange {
                    file_index,
                    offset: abs_offset,
                    len: byte_len,
                },
            },
        );
    }

    Ok(ParsedGgufShard {
        kv,
        string_arrays,
        tensors,
        alignment,
    })
}

fn discover_gguf_splits(first_path: &Path, split_count: usize) -> Result<Vec<PathBuf>, QuantError> {
    let fname = first_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| QuantError::InvalidHeader("invalid GGUF split filename".into()))?;
    let suffix = format!("-00001-of-{split_count:05}.gguf");
    let prefix = fname.strip_suffix(&suffix).ok_or_else(|| {
        QuantError::InvalidHeader(format!(
            "split GGUF file {fname} does not match expected *{suffix} naming"
        ))
    })?;
    let dir = first_path.parent().unwrap_or_else(|| Path::new("."));
    let mut paths = Vec::with_capacity(split_count);
    for idx in 1..=split_count {
        let candidate = dir.join(format!("{prefix}-{idx:05}-of-{split_count:05}.gguf"));
        if !candidate.is_file() {
            return Err(QuantError::InvalidHeader(format!(
                "missing GGUF split shard {}",
                candidate.display()
            )));
        }
        paths.push(candidate);
    }
    Ok(paths)
}

fn align_up_u64(val: u64, align: u64) -> Result<u64, QuantError> {
    let mask = align - 1;
    val.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| QuantError::OutOfBounds("alignment overflow".into()))
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
