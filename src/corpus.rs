//! Streaming multi-domain corpus loader for MOHAWK distillation.
//!
//! [`load_corpus_from_path`] accepts a single text file (`.txt`, `.md`,
//! `.jsonl`, `.rs`, `.py`) or a directory, which is walked recursively in
//! deterministic alphabetical order while hidden entries, unsupported
//! extensions and binary files (NUL-byte heuristic on the first buffered
//! block) are ignored. Files are read line by line so multi-gigabyte
//! corpora never sit fully in RAM: every byte folds into an incremental
//! SHA-256 `corpus_sha256` fingerprint (identical to
//! `crate::surreal_mlops::sha256_hex` over the concatenated raw bytes of
//! the processed files, in walk order), text is tokenized in bounded
//! line-aligned chunks, and exact-`seq_len` windows are packed with the
//! configured `stride` (never crossing file boundaries) up to `max_seqs`.
//! The packed windows are then shuffled with a seeded Fisher-Yates so every
//! MOHAWK mini-batch sees multi-domain diversity instead of monotopic
//! blocks, and degenerate windows (fewer than 4 unique tokens) are dropped.

use anyhow::{anyhow, bail, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

/// File extensions accepted by the corpus walker.
pub const SUPPORTED_EXTENSIONS: &[&str] = &["txt", "md", "jsonl", "rs", "py"];

/// Fallback JSONL fields probed (in order) when `CorpusConfig::jsonl_field`
/// is absent from a record.
const JSONL_FALLBACK_FIELDS: &[&str] = &["content", "prompt"];

/// Minimum number of distinct tokens for a window to be non-degenerate.
const MIN_UNIQUE_TOKENS: usize = 4;

/// Text bytes buffered before a streaming tokenization flush. Flushes only
/// happen on line boundaries, so words are never split mid-chunk.
const TEXT_FLUSH_BYTES: usize = 64 * 1024;

/// Read-buffer size; the first `fill_buf` also serves as the binary scan.
const READ_BUFFER_BYTES: usize = 64 * 1024;

/// Streaming corpus loader configuration.
#[derive(Debug, Clone)]
pub struct CorpusConfig {
    /// Exact token length of every packed window.
    pub seq_len: usize,
    /// Start step between consecutive windows; `0` means "default to
    /// `seq_len`" and values below `seq_len` produce overlapping windows.
    pub stride: usize,
    /// Maximum number of packed windows to return.
    pub max_seqs: usize,
    /// Deterministic seed for the Fisher-Yates window shuffle.
    pub seed: u64,
    /// JSONL field holding the document text.
    pub jsonl_field: String,
}

impl Default for CorpusConfig {
    fn default() -> Self {
        Self {
            seq_len: 32,
            stride: 32,
            max_seqs: 16,
            seed: 42,
            jsonl_field: "text".to_string(),
        }
    }
}

impl CorpusConfig {
    /// Effective stride: `0` (an unset/absent value) defaults to `seq_len`.
    fn effective_stride(&self) -> usize {
        if self.stride == 0 {
            self.seq_len
        } else {
            self.stride
        }
    }
}

/// Corpus loaded and packed for MOHAWK calibration.
#[derive(Debug, Clone)]
pub struct LoadedCorpus {
    /// Packed, shuffled, non-degenerate windows of exactly `seq_len` tokens.
    pub sequences: Vec<Vec<u32>>,
    /// Number of text files actually read (hidden/binary files excluded).
    pub total_source_files: usize,
    /// Total bytes read from the processed source files.
    pub total_source_bytes: u64,
    /// Total tokens produced by tokenization (before window packing).
    pub total_tokens: usize,
    /// SHA-256 fingerprint of the concatenated source bytes in walk order.
    pub corpus_sha256: String,
}

/// Incremental SHA-256 (same FIPS 180-4 core as
/// `crate::surreal_mlops::sha256_hex`) so the corpus fingerprint can be
/// updated while streaming instead of buffering the whole corpus in RAM.
#[derive(Debug, Clone)]
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    /// Feed more bytes into the fingerprint (streaming).
    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buffer_len > 0 && !data.is_empty() {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    /// FIPS 180-4 compression over one 64-byte block.
    fn compress(&mut self, chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = self.state[0];
        let mut b = self.state[1];
        let mut c = self.state[2];
        let mut d = self.state[3];
        let mut e = self.state[4];
        let mut f = self.state[5];
        let mut g = self.state[6];
        let mut h = self.state[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    /// Consume the hasher and return the lowercase-hex digest.
    fn finalize(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0x00]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

/// Streaming corpus state: hashes raw bytes, accumulates per-file token
/// streams and packs windows incrementally, so RAM stays bounded by
/// `seq_len` + `stride` + one text chunk regardless of corpus size.
struct CorpusLoader<'a> {
    tokenizer: &'a Tokenizer,
    seq_len: usize,
    stride: usize,
    max_seqs: usize,
    hasher: Sha256,
    /// Tokens of the current file not yet dropped or packed.
    stream: Vec<u32>,
    /// Start (inside `stream`) of the next window to pack.
    window_start: usize,
    windows: Vec<Vec<u32>>,
    text_buffer: String,
    total_tokens: usize,
    total_source_bytes: u64,
    total_source_files: usize,
}

impl<'a> CorpusLoader<'a> {
    /// Append corpus text; flush to the tokenizer once the buffer is large
    /// enough (only ever on a line boundary).
    fn push_text(&mut self, text: &str) -> Result<()> {
        self.text_buffer.push_str(text);
        if self.text_buffer.len() >= TEXT_FLUSH_BYTES {
            self.flush_text()?;
        }
        Ok(())
    }

    /// Tokenize the buffered text, count the tokens and pack new windows.
    fn flush_text(&mut self) -> Result<()> {
        if self.text_buffer.is_empty() {
            return Ok(());
        }
        let ids = self
            .tokenizer
            .encode(self.text_buffer.as_str(), true)
            .map_err(|e| anyhow!("tokenizer encode error on corpus chunk: {e}"))?
            .get_ids()
            .to_vec();
        self.total_tokens += ids.len();
        self.stream.extend_from_slice(&ids);
        self.text_buffer.clear();
        self.emit_windows();
        Ok(())
    }

    /// Pack windows of exactly `seq_len` tokens starting every `stride`
    /// tokens, bounded by `max_seqs`. The consumed stream prefix is dropped
    /// so memory stays constant for arbitrarily large files.
    fn emit_windows(&mut self) {
        while self.window_start + self.seq_len <= self.stream.len()
            && self.windows.len() < self.max_seqs
        {
            let window = self.stream[self.window_start..self.window_start + self.seq_len].to_vec();
            self.windows.push(window);
            self.window_start += self.stride;
        }
        if self.window_start > 0 {
            let drop = self.window_start.min(self.stream.len());
            self.stream.drain(..drop);
            self.window_start = 0;
        }
    }

    /// Finish the current file: flush remaining text and drop the
    /// sub-`seq_len` tail so windows never cross file boundaries.
    fn finish_file(&mut self) -> Result<()> {
        self.flush_text()?;
        self.stream.clear();
        self.window_start = 0;
        Ok(())
    }

    /// Stream one file line by line: hash the raw bytes, extract JSONL
    /// fields (or feed the raw text) and skip binary files (NUL byte in
    /// the first buffered block). Malformed JSONL lines are skipped.
    fn process_file(&mut self, path: &Path, is_jsonl: bool, jsonl_field: &str) -> Result<()> {
        let file = File::open(path)
            .map_err(|e| anyhow!("failed to open corpus file {}: {e}", path.display()))?;
        let mut reader = BufReader::with_capacity(READ_BUFFER_BYTES, file);

        // Binary rejection: a NUL byte anywhere in the first buffered block.
        let peek = reader
            .fill_buf()
            .map_err(|e| anyhow!("failed to read corpus file {}: {e}", path.display()))?;
        if peek.contains(&0u8) {
            return Ok(());
        }

        let mut line_buf: Vec<u8> = Vec::with_capacity(1024);
        loop {
            line_buf.clear();
            let n = reader
                .read_until(b'\n', &mut line_buf)
                .map_err(|e| anyhow!("failed to stream corpus file {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            self.hasher.update(&line_buf);
            self.total_source_bytes += n as u64;
            let line = String::from_utf8_lossy(&line_buf);
            if is_jsonl {
                if let Some(text) = extract_jsonl_field(&line, jsonl_field) {
                    self.push_text(&text)?;
                    self.push_text("\n")?;
                }
            } else {
                self.push_text(&line)?;
            }
        }
        self.finish_file()?;
        self.total_source_files += 1;
        Ok(())
    }
}

/// Load a corpus from `path` (single supported file or directory) into
/// packed, shuffled, deterministic windows of exactly `cfg.seq_len` tokens.
pub fn load_corpus_from_path(
    path: &Path,
    tokenizer: &Tokenizer,
    cfg: &CorpusConfig,
) -> Result<LoadedCorpus> {
    if cfg.seq_len == 0 {
        bail!("CorpusConfig::seq_len must be at least 1");
    }
    if cfg.max_seqs == 0 {
        bail!("CorpusConfig::max_seqs must be at least 1");
    }
    let files = collect_supported_files(path)?;
    if files.is_empty() {
        bail!(
            "no supported corpus files (.txt/.md/.jsonl/.rs/.py) under {}",
            path.display()
        );
    }

    let mut loader = CorpusLoader {
        tokenizer,
        seq_len: cfg.seq_len,
        stride: cfg.effective_stride().max(1),
        max_seqs: cfg.max_seqs,
        hasher: Sha256::new(),
        stream: Vec::new(),
        window_start: 0,
        windows: Vec::new(),
        text_buffer: String::new(),
        total_tokens: 0,
        total_source_bytes: 0,
        total_source_files: 0,
    };

    for file_path in &files {
        let is_jsonl = file_path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("jsonl"))
            .unwrap_or(false);
        loader.process_file(file_path, is_jsonl, &cfg.jsonl_field)?;
    }

    // Deterministic multi-domain shuffle, then degenerate filtering.
    let mut sequences = loader.windows;
    fisher_yates_shuffle(&mut sequences, cfg.seed);
    sequences.retain(|sequence| !is_degenerate(sequence));

    if sequences.is_empty() {
        bail!(
            "corpus {} produced 0 non-degenerate sequences ({} tokens across {} files); \
             lower seq_len or provide a more diverse corpus",
            path.display(),
            loader.total_tokens,
            loader.total_source_files
        );
    }

    Ok(LoadedCorpus {
        total_source_files: loader.total_source_files,
        total_source_bytes: loader.total_source_bytes,
        total_tokens: loader.total_tokens,
        corpus_sha256: loader.hasher.finalize(),
        sequences,
    })
}

/// Deterministically enumerate the corpus files: a single supported file,
/// or a recursive alphabetical walk of a directory (hidden entries and
/// unsupported extensions skipped; symlinked directories are not traversed
/// so the walk cannot loop).
fn collect_supported_files(root: &Path) -> Result<Vec<PathBuf>> {
    if root.is_file() {
        if has_supported_extension(root) {
            return Ok(vec![root.to_path_buf()]);
        }
        bail!(
            "corpus file {} has unsupported type (expected .txt/.md/.jsonl/.rs/.py)",
            root.display()
        );
    }
    let meta = std::fs::metadata(root)
        .map_err(|e| anyhow!("cannot access corpus path {}: {e}", root.display()))?;
    if !meta.is_dir() {
        bail!(
            "corpus path {} is neither a regular file nor a directory",
            root.display()
        );
    }
    let mut files = Vec::new();
    walk_dir_sorted(root, &mut files)?;
    Ok(files)
}

fn has_supported_extension(path: &Path) -> bool {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some(ext) => SUPPORTED_EXTENSIONS.contains(&ext),
        None => false,
    }
}

/// Hidden entries (leading dot in the file name) are skipped during walks.
fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .map(|name| name.to_string_lossy().starts_with('.'))
        .unwrap_or(false)
}

/// Depth-first walk with children sorted by file name (byte order), which
/// yields a globally deterministic alphabetical file sequence.
fn walk_dir_sorted(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let read_dir = std::fs::read_dir(dir)
        .map_err(|e| anyhow!("cannot read corpus directory {}: {e}", dir.display()))?;
    let mut entries: Vec<(String, PathBuf, bool)> = read_dir
        .filter_map(|entry| entry.ok())
        .map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            // DirEntry::file_type does not follow symlinks (loop-proof).
            let is_dir = entry
                .file_type()
                .map(|kind| kind.is_dir())
                .unwrap_or(false);
            (name, entry.path(), is_dir)
        })
        .filter(|(_, path, _)| !is_hidden(path))
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, path, is_dir) in entries {
        if is_dir {
            walk_dir_sorted(&path, out)?;
        } else if has_supported_extension(&path) {
            out.push(path);
        }
    }
    Ok(())
}

/// Extract the document text from one JSONL record: `jsonl_field` first,
/// then the `content` and `prompt` fallbacks. Blank lines, malformed JSON
/// and records without a usable text field are skipped (robust streaming).
fn extract_jsonl_field(line: &str, jsonl_field: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let value: serde_json::Value = match serde_json::from_str(trimmed) {
        Ok(value) => value,
        Err(_) => return None,
    };
    for candidate in [
        jsonl_field,
        JSONL_FALLBACK_FIELDS[0],
        JSONL_FALLBACK_FIELDS[1],
    ] {
        if let Some(text) = value.get(candidate).and_then(|field| field.as_str()) {
            return Some(text.to_string());
        }
    }
    None
}

/// Deterministic Fisher-Yates (descending) shuffle driven by xorshift64 so
/// the packed window order is fully determined by `cfg.seed`.
fn fisher_yates_shuffle<T>(items: &mut [T], seed: u64) {
    if items.len() < 2 {
        return;
    }
    let mut state = if seed == 0 {
        0x9E37_79B9_7F4A_7C15 // xorshift64 is stuck at 0; remap seed 0
    } else {
        seed
    };
    for i in (1..items.len()).rev() {
        let j = (xorshift64(&mut state) % (i as u64 + 1)) as usize;
        items.swap(i, j);
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Degenerate windows: empty or fewer than `MIN_UNIQUE_TOKENS` distinct
/// tokens (all-repetitive text such as "a a a a").
fn is_degenerate(sequence: &[u32]) -> bool {
    if sequence.is_empty() {
        return true;
    }
    let unique: HashSet<u32> = sequence.iter().copied().collect();
    unique.len() < MIN_UNIQUE_TOKENS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Number of `w{i}` words in the offline test vocabulary.
    const TEST_VOCAB_SIZE: usize = 48;

    /// Build an in-memory `WordLevel` tokenizer (Whitespace pre-tokenizer)
    /// mapping `w{i}` -> `i` for `i` in `0..TEST_VOCAB_SIZE` plus `<unk>`.
    /// It is deserialized from the canonical `tokenizer.json` schema, so no
    /// network, no files and no trainer are involved.
    fn test_tokenizer() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for i in 0..TEST_VOCAB_SIZE {
            vocab.insert(format!("w{i}"), serde_json::json!(i as u32));
        }
        vocab.insert("<unk>".to_string(), serde_json::json!(9999u32));
        let spec = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<unk>",
            },
        });
        serde_json::from_str(spec.to_string().as_str()).expect("tokenizer spec must deserialize")
    }

    /// Vocabulary words `lo..hi` joined by single spaces (token stream =
    /// `lo..hi`), the text form of a known token sequence.
    fn words_range(lo: usize, hi: usize) -> String {
        (lo..hi).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ")
    }

    fn words_text(n: usize) -> String {
        words_range(0, n)
    }

    /// Sort windows by content so shuffle order does not affect comparisons.
    fn sorted_windows(sequences: &[Vec<u32>]) -> Vec<Vec<u32>> {
        let mut copy = sequences.to_vec();
        copy.sort();
        copy
    }

    /// Pre-shuffle windows of `tokens` with the given stride.
    fn expected_windows(tokens: &[u32], seq_len: usize, stride: usize) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let mut start = 0;
        while start + seq_len <= tokens.len() {
            out.push(tokens[start..start + seq_len].to_vec());
            start += stride;
        }
        out
    }

    #[test]
    fn test_incremental_sha256_matches_surreal_mlops_hex() {
        let cases: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"abc".to_vec(),
            b"hello world".to_vec(),
            vec![b'x'; 55],
            vec![b'x'; 56],
            vec![b'x'; 63],
            vec![b'x'; 64],
            vec![b'x'; 65],
            vec![b'x'; 120],
            (0..1000u32).flat_map(|v| v.to_be_bytes()).collect(),
        ];
        for case in cases {
            let mut incremental = Sha256::new();
            incremental.update(&case);
            assert_eq!(
                incremental.finalize(),
                crate::surreal_mlops::sha256_hex(&case),
                "mismatch for len {}",
                case.len()
            );
        }
        // Multi-update streaming with odd chunk sizes across block boundaries.
        let data: Vec<u8> = (0..500u32).flat_map(|v| v.to_be_bytes()).collect();
        let mut incremental = Sha256::new();
        for chunk in data.chunks(7) {
            incremental.update(chunk);
        }
        incremental.update(b"");
        assert_eq!(incremental.finalize(), crate::surreal_mlops::sha256_hex(&data));
    }

    #[test]
    fn test_corpus_config_defaults() {
        let cfg = CorpusConfig::default();
        assert_eq!(cfg.jsonl_field, "text");
        assert_eq!(cfg.stride, cfg.seq_len);
        assert_eq!(cfg.seed, 42);
        assert!(cfg.seq_len >= 1);
        assert!(cfg.max_seqs >= 1);
    }

    #[test]
    fn test_load_single_txt_file_packs_exact_windows() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("corpus.txt");
        let text = format!("{}\n", words_text(24));
        std::fs::write(&file, &text).unwrap();

        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig {
            seq_len: 8,
            stride: 8,
            max_seqs: 100,
            seed: 42,
            jsonl_field: "text".to_string(),
        };
        let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();

        assert_eq!(loaded.total_source_files, 1);
        assert_eq!(loaded.total_source_bytes, text.len() as u64);
        assert_eq!(loaded.total_tokens, 24);
        assert_eq!(loaded.sequences.len(), 3);
        for sequence in &loaded.sequences {
            assert_eq!(sequence.len(), 8);
        }
        let expected: Vec<Vec<u32>> = (0..3).map(|w| (w * 8..w * 8 + 8).collect()).collect();
        assert_eq!(sorted_windows(&loaded.sequences), expected);
        // The fingerprint covers exactly the raw file bytes.
        assert_eq!(
            loaded.corpus_sha256,
            crate::surreal_mlops::sha256_hex(text.as_bytes())
        );
    }

    #[test]
    fn test_load_jsonl_text_field_and_fallbacks() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("docs.jsonl");
        let lines = [
            r#"{"text": "w0 w1 w2 w3 w4 w5 w6 w7"}"#,
            r#"{"content": "w8 w9 w10 w11 w12 w13 w14 w15"}"#,
            r#"{"prompt": "w16 w17 w18 w19 w20 w21 w22 w23"}"#,
            r#"{"text": 12345}"#,
            "definitely not json",
        ];
        let body = lines.join("\n");
        std::fs::write(&file, &body).unwrap();

        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig {
            seq_len: 8,
            stride: 8,
            max_seqs: 100,
            seed: 42,
            jsonl_field: "text".to_string(),
        };
        let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();

        assert_eq!(loaded.total_source_files, 1);
        assert_eq!(loaded.total_source_bytes, body.len() as u64);
        assert_eq!(loaded.total_tokens, 24);
        assert_eq!(loaded.sequences.len(), 3);
        let expected: Vec<Vec<u32>> = vec![
            (0..8).collect(),
            (8..16).collect(),
            (16..24).collect(),
        ];
        assert_eq!(sorted_windows(&loaded.sequences), expected);
        // Raw JSONL bytes (not the extracted fields) form the fingerprint.
        assert_eq!(
            loaded.corpus_sha256,
            crate::surreal_mlops::sha256_hex(body.as_bytes())
        );
    }

    #[test]
    fn test_load_jsonl_custom_field_wins_over_fallbacks() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("docs.jsonl");
        let body =
            r#"{"content": "w0 w1 w2 w3 w4 w5 w6 w7", "text": "w24 w25 w26 w27 w28 w29 w30 w31"}"#;
        std::fs::write(&file, body).unwrap();

        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig {
            seq_len: 8,
            stride: 8,
            max_seqs: 100,
            seed: 42,
            jsonl_field: "content".to_string(),
        };
        let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();

        assert_eq!(loaded.total_tokens, 8);
        assert_eq!(loaded.sequences.len(), 1);
        assert_eq!(loaded.sequences[0], (0..8).collect::<Vec<u32>>());
    }

    #[test]
    fn test_directory_walk_is_deterministic_and_filters_hidden_binary() {
        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig {
            seq_len: 8,
            stride: 8,
            max_seqs: 100,
            seed: 42,
            jsonl_field: "text".to_string(),
        };

        let build_tree = |root: &Path, reverse: bool| {
            std::fs::create_dir_all(root.join("sub")).unwrap();
            let mut files = vec![
                (root.join("a.txt"), words_range(0, 8)),
                (root.join("b.md"), words_range(8, 16)),
                (root.join("sub").join("nested.py"), words_range(16, 24)),
                (root.join("sub").join("nested.rs"), words_range(24, 32)),
                (root.join(".hidden.txt"), words_range(32, 40)),
                (root.join("image.bin"), words_range(40, 44)),
            ];
            if reverse {
                files.reverse();
            }
            for (path, text) in &files {
                std::fs::write(path, format!("{text}\n")).unwrap();
            }
            // Binary file with a supported extension: skipped by the NUL scan.
            std::fs::write(root.join("data.jsonl"), b"\x00binary\x00junk\n").unwrap();
        };

        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        build_tree(dir_a.path(), false);
        build_tree(dir_b.path(), true);
        let loaded_a = load_corpus_from_path(dir_a.path(), &tokenizer, &cfg).unwrap();
        let loaded_b = load_corpus_from_path(dir_b.path(), &tokenizer, &cfg).unwrap();

        assert_eq!(loaded_a.corpus_sha256, loaded_b.corpus_sha256);
        assert_eq!(loaded_a.sequences, loaded_b.sequences);
        assert_eq!(loaded_a.total_source_files, 4);
        assert_eq!(loaded_a.total_tokens, 32);
        let mut expected_bytes = 0u64;
        let mut concatenated = Vec::new();
        for rel in ["a.txt", "b.md", "sub/nested.py", "sub/nested.rs"] {
            let bytes = std::fs::read(dir_a.path().join(rel)).unwrap();
            expected_bytes += bytes.len() as u64;
            concatenated.extend_from_slice(&bytes);
        }
        assert_eq!(loaded_a.total_source_bytes, expected_bytes);
        assert_eq!(
            loaded_a.corpus_sha256,
            crate::surreal_mlops::sha256_hex(&concatenated)
        );
        let expected: Vec<Vec<u32>> = vec![
            (0..8).collect(),
            (8..16).collect(),
            (16..24).collect(),
            (24..32).collect(),
        ];
        assert_eq!(sorted_windows(&loaded_a.sequences), expected);
    }

    #[test]
    fn test_stride_below_seq_len_produces_overlapping_windows() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("corpus.txt");
        std::fs::write(&file, words_text(16)).unwrap();
        let tokenizer = test_tokenizer();
        let tokens: Vec<u32> = (0..16).collect();

        // stride=2 < seq_len=4: windows start at 0,2,4,6,8,10,12 -> 7 windows.
        let cfg = CorpusConfig {
            seq_len: 4,
            stride: 2,
            max_seqs: 100,
            seed: 42,
            jsonl_field: "text".to_string(),
        };
        let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();
        assert_eq!(loaded.sequences.len(), 7);
        assert_eq!(sorted_windows(&loaded.sequences), expected_windows(&tokens, 4, 2));

        // stride=0 defaults to seq_len: 4 disjoint windows.
        let cfg = CorpusConfig {
            stride: 0,
            ..cfg.clone()
        };
        let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();
        assert_eq!(loaded.sequences.len(), 4);
        assert_eq!(sorted_windows(&loaded.sequences), expected_windows(&tokens, 4, 4));

        // stride=6 > seq_len: windows start at 0,6,12 -> 3 windows.
        let cfg = CorpusConfig {
            stride: 6,
            ..cfg
        };
        let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();
        assert_eq!(loaded.sequences.len(), 3);
        assert_eq!(sorted_windows(&loaded.sequences), expected_windows(&tokens, 4, 6));
    }

    #[test]
    fn test_max_seqs_caps_window_count() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("corpus.txt");
        std::fs::write(&file, words_text(40)).unwrap();
        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig {
            seq_len: 4,
            stride: 4,
            max_seqs: 3,
            seed: 42,
            jsonl_field: "text".to_string(),
        };
        let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();

        let tokens: Vec<u32> = (0..40).collect();
        let all = expected_windows(&tokens, 4, 4);
        assert_eq!(all.len(), 10);
        assert_eq!(loaded.sequences.len(), 3);
        for sequence in &loaded.sequences {
            assert!(all.contains(sequence));
        }
        assert_eq!(loaded.total_tokens, 40);
    }

    #[test]
    fn test_seed_determines_shuffle_and_sha_is_seed_independent() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("corpus.txt");
        std::fs::write(&file, words_text(48)).unwrap();
        let tokenizer = test_tokenizer();
        let base = CorpusConfig {
            seq_len: 4,
            stride: 4,
            max_seqs: 100,
            seed: 42,
            jsonl_field: "text".to_string(),
        };

        let loaded_42a = load_corpus_from_path(&file, &tokenizer, &base).unwrap();
        let loaded_42b = load_corpus_from_path(&file, &tokenizer, &base).unwrap();
        assert_eq!(loaded_42a.sequences, loaded_42b.sequences);
        assert_eq!(loaded_42a.corpus_sha256, loaded_42b.corpus_sha256);
        assert_eq!(loaded_42a.sequences.len(), 12);

        let mut other = base.clone();
        other.seed = 43;
        let loaded_43 = load_corpus_from_path(&file, &tokenizer, &other).unwrap();
        assert_eq!(loaded_43.corpus_sha256, loaded_42a.corpus_sha256);
        assert_ne!(loaded_43.sequences, loaded_42a.sequences);
        assert_eq!(
            sorted_windows(&loaded_43.sequences),
            sorted_windows(&loaded_42a.sequences)
        );
    }

    #[test]
    fn test_degenerate_repetitive_sequences_are_filtered() {
        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig {
            seq_len: 4,
            stride: 4,
            max_seqs: 100,
            seed: 42,
            jsonl_field: "text".to_string(),
        };

        // Fully repetitive corpus: every window is degenerate -> error.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("repetitive.txt");
        std::fs::write(&file, "w0 ".repeat(12)).unwrap();
        let error = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap_err();
        assert!(error.to_string().contains("0 non-degenerate sequences"));

        // Mixed corpus: only the repetitive file's windows are dropped.
        let mixed = tempfile::tempdir().unwrap();
        std::fs::write(mixed.path().join("bad.txt"), "w1 w1 w1 w1 w1 w1 w1 w1").unwrap();
        std::fs::write(mixed.path().join("good.txt"), words_text(8)).unwrap();
        let loaded = load_corpus_from_path(mixed.path(), &tokenizer, &cfg).unwrap();
        let expected: Vec<Vec<u32>> = vec![(0..4).collect(), (4..8).collect()];
        assert_eq!(sorted_windows(&loaded.sequences), expected);
        for sequence in &loaded.sequences {
            let unique: HashSet<u32> = sequence.iter().copied().collect();
            assert!(unique.len() >= MIN_UNIQUE_TOKENS);
        }
        // The repetitive file still counts for files/tokens/fingerprint.
        assert_eq!(loaded.total_source_files, 2);
        assert_eq!(loaded.total_tokens, 16);
    }

    #[test]
    fn test_large_file_streams_in_chunks_with_bounded_windows() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("big.txt");
        // ~180 KiB: forces multiple TEXT_FLUSH_BYTES streaming flushes.
        let mut text = String::new();
        let mut word = 0usize;
        while text.len() < 180 * 1024 {
            for _ in 0..16 {
                text.push_str(&format!("w{} ", word % TEST_VOCAB_SIZE));
                word += 1;
            }
            text.push('\n');
        }
        std::fs::write(&file, &text).unwrap();

        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig {
            seq_len: 32,
            stride: 32,
            max_seqs: 500,
            seed: 42,
            jsonl_field: "text".to_string(),
        };
        let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();

        assert_eq!(loaded.total_source_files, 1);
        assert_eq!(loaded.total_tokens, word);
        assert_eq!(loaded.sequences.len(), 500);
        let tokens: Vec<u32> = (0..word).map(|i| (i % TEST_VOCAB_SIZE) as u32).collect();
        let expected = expected_windows(&tokens, 32, 32);
        assert!(expected.len() >= 500);
        assert_eq!(
            sorted_windows(&loaded.sequences),
            sorted_windows(&expected[..500])
        );
    }

    #[test]
    fn test_single_code_files_are_loaded_like_text() {
        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig {
            seq_len: 4,
            stride: 4,
            max_seqs: 100,
            seed: 42,
            jsonl_field: "text".to_string(),
        };
        for name in ["main.rs", "script.py"] {
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join(name);
            std::fs::write(&file, words_text(8)).unwrap();
            let loaded = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap();
            assert_eq!(loaded.total_source_files, 1);
            assert_eq!(loaded.sequences.len(), 2);
        }
    }

    #[test]
    fn test_unsupported_single_file_and_empty_directory_are_rejected() {
        let tokenizer = test_tokenizer();
        let cfg = CorpusConfig::default();

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        std::fs::write(&file, "junk").unwrap();
        let error = load_corpus_from_path(&file, &tokenizer, &cfg).unwrap_err();
        assert!(error.to_string().contains("unsupported type"));

        let empty = tempfile::tempdir().unwrap();
        let error = load_corpus_from_path(empty.path(), &tokenizer, &cfg).unwrap_err();
        assert!(error.to_string().contains("no supported corpus files"));
    }
}
