//! Python-compatible `json.dumps` for the chat template `tojson` filter.
//!
//! Matches CPython's `json.dumps(obj, ensure_ascii=...)`:
//! - Separators `", "` and `": "`.
//! - Caller key order preserved (relies on `serde_json/preserve_order` and `minijinja/preserve_order`).
//! - Strings escape `\"`, `\\`, `\b`, `\f`, `\n`, `\r`, `\t`, and other control characters `< 0x20`
//!   as `\u00xx` (lowercase hex). Non-ASCII characters are emitted raw when `ensure_ascii == false`
//!   and escaped as `\uXXXX` (UTF-16 surrogate pairs for code points `> 0xFFFF`) when
//!   `ensure_ascii == true`. HTML characters (`<`, `>`, `&`, `'`) and `/` are never escaped.
//! - Integers print exact at any size (including arbitrary-precision integers via
//!   `serde_json/arbitrary_precision` and [`BigInt`]).
//! - Floats print using Python's shortest round-trip `repr(float)` (`1.0`, `-0.0`, `1e-05`, `1e+22`).

use std::fmt::{self, Write as _};
use std::sync::Arc;

use minijinja::value::{Object, ObjectRepr, Value as MjValue, ValueKind};
use serde_json::Value as JsonValue;

/// Arbitrary-precision integer wrapper stored as a `minijinja::Value` object for integers that
/// exceed `i128` / `u128`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BigInt(String);

impl BigInt {
    /// Wrap a canonical decimal integer string (no leading `+`, `"-0"` normalized to `"0"`).
    pub fn new(digits: String) -> Self {
        Self(digits)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Object for BigInt {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Plain
    }

    fn is_true(self: &Arc<Self>) -> bool {
        self.0 != "0"
    }
}

/// Canonicalize a JSON integer token (a number with no `.`, `e`, or `E`).
pub(crate) fn canonical_json_int(raw: &str) -> &str {
    if raw == "-0" { "0" } else { raw }
}

/// Returns `true` iff a raw JSON number token represents a JSON integer (no `.`, `e`, or `E`).
pub(crate) fn is_json_int_spelling(raw: &str) -> bool {
    !raw.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'))
}

/// Format an `f64` identically to Python's `json.dumps(x)` / `repr(float)`.
pub fn format_py_float_json(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_owned();
    }
    if x.is_infinite() {
        return if x.is_sign_negative() {
            "-Infinity".to_owned()
        } else {
            "Infinity".to_owned()
        };
    }
    format_py_float_finite(x)
}

/// Format an `f64` identically to Python's `str(x)`.
pub fn format_py_float_str(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    format_py_float_finite(x)
}

fn format_py_float_finite(x: f64) -> String {
    debug_assert!(x.is_finite());
    let mut out = String::with_capacity(24);
    if x.is_sign_negative() {
        out.push('-');
    }
    let abs_x = x.abs();
    if abs_x == 0.0 {
        out.push_str("0.0");
        return out;
    }

    // Rust's `{:e}` emits the shortest round-trip decimal representation (Dragonbox/Ryū,
    // tie-to-even), matching CPython's David Gay `dtoa` mode-0 shortest digits and exponent.
    let sci = format!("{abs_x:e}");
    let (mantissa, exp_str) = sci
        .split_once('e')
        .expect("scientific notation always contains 'e'");
    let exp: i32 = exp_str.parse().expect("valid exponent from f64 {:e}");

    let mut digits = String::with_capacity(mantissa.len());
    for b in mantissa.bytes() {
        if b != b'.' {
            digits.push(b as char);
        }
    }
    debug_assert!(!digits.is_empty());

    // CPython `format_float_short`: scientific notation iff exp < -4 or exp >= 16.
    if !(-4..16).contains(&exp) {
        out.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exp < 0 {
            out.push('-');
            let abs_exp = exp.unsigned_abs();
            if abs_exp < 10 {
                out.push('0');
            }
            let _ = write!(out, "{abs_exp}");
        } else {
            out.push('+');
            let abs_exp = exp as u32;
            if abs_exp < 10 {
                out.push('0');
            }
            let _ = write!(out, "{abs_exp}");
        }
    } else if exp < 0 {
        // -4 <= exp <= -1: "0." + (-exp - 1) zeros + digits
        out.push_str("0.");
        for _ in 0..(-exp - 1) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        // 0 <= exp <= 15
        let int_len = (exp + 1) as usize;
        if int_len < digits.len() {
            out.push_str(&digits[..int_len]);
            out.push('.');
            out.push_str(&digits[int_len..]);
        } else {
            out.push_str(&digits);
            for _ in digits.len()..int_len {
                out.push('0');
            }
            out.push_str(".0");
        }
    }
    out
}

/// Serialize a `serde_json::Value` identically to Python's `json.dumps(val, ensure_ascii=...)`.
pub fn dumps(val: &JsonValue, ensure_ascii: bool) -> String {
    let mut out = String::new();
    write_json_value(&mut out, val, ensure_ascii);
    out
}

/// Serialize a `minijinja::Value` identically to Python's `json.dumps(val, ensure_ascii=...)`.
pub fn dumps_mj(val: &MjValue, ensure_ascii: bool) -> String {
    dumps_mj_with(
        val,
        &DumpOpts {
            ensure_ascii,
            ..DumpOpts::default()
        },
    )
}

/// Python `json.dumps` options beyond `ensure_ascii` (`separators`, `sort_keys`), as transformers'
/// `tojson` filter passes them (Inkling 2's template uses both).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DumpOpts {
    pub ensure_ascii: bool,
    /// Between items (Python's default `", "`).
    pub item_sep: String,
    /// Between a key and its value (Python's default `": "`).
    pub key_sep: String,
    /// Object keys in code point order at every depth (Python `sort_keys=True`).
    pub sort_keys: bool,
}

impl Default for DumpOpts {
    fn default() -> Self {
        Self {
            ensure_ascii: true,
            item_sep: ", ".to_owned(),
            key_sep: ": ".to_owned(),
            sort_keys: false,
        }
    }
}

/// [`dumps_mj`] with every option of [`DumpOpts`].
pub fn dumps_mj_with(val: &MjValue, opts: &DumpOpts) -> String {
    let mut out = String::new();
    write_mj_value(&mut out, val, opts);
    out
}

fn write_json_string(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && !c.is_ascii() => {
                let cp = c as u32;
                if cp <= 0xFFFF {
                    let _ = write!(out, "\\u{cp:04x}");
                } else {
                    let u = cp - 0x10000;
                    let hi = 0xD800 + (u >> 10);
                    let lo = 0xDC00 + (u & 0x3FF);
                    let _ = write!(out, "\\u{hi:04x}\\u{lo:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_value(out: &mut String, val: &JsonValue, ensure_ascii: bool) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            let raw = n.as_str();
            if is_json_int_spelling(raw) {
                out.push_str(canonical_json_int(raw));
            } else if let Ok(f) = raw.parse::<f64>() {
                out.push_str(&format_py_float_json(f));
            } else {
                out.push_str(raw);
            }
        }
        JsonValue::String(s) => write_json_string(out, s, ensure_ascii),
        JsonValue::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json_value(out, item, ensure_ascii);
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json_string(out, k, ensure_ascii);
                out.push_str(": ");
                write_json_value(out, v, ensure_ascii);
            }
            out.push('}');
        }
    }
}

fn write_mj_value(out: &mut String, val: &MjValue, opts: &DumpOpts) {
    let ensure_ascii = opts.ensure_ascii;
    if val.is_undefined() || val.is_none() {
        out.push_str("null");
        return;
    }
    if let Some(big) = val.downcast_object_ref::<BigInt>() {
        out.push_str(big.as_str());
        return;
    }
    match val.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if val.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if val.is_integer() {
                if let Ok(i) = i128::try_from(val.clone()) {
                    let _ = write!(out, "{i}");
                } else if let Ok(u) = u128::try_from(val.clone()) {
                    let _ = write!(out, "{u}");
                } else {
                    let _ = write!(out, "{val}");
                }
            } else if let Ok(f) = f64::try_from(val.clone()) {
                out.push_str(&format_py_float_json(f));
            } else {
                let _ = write!(out, "{val}");
            }
        }
        ValueKind::String => {
            write_json_string(out, val.as_str().unwrap_or(""), ensure_ascii);
        }
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            if let Ok(iter) = val.try_iter() {
                for (i, item) in iter.enumerate() {
                    if i > 0 {
                        out.push_str(&opts.item_sep);
                    }
                    write_mj_value(out, &item, opts);
                }
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            if let Ok(iter) = val.try_iter() {
                let mut keys: Vec<MjValue> = iter.collect();
                if opts.sort_keys {
                    keys.sort_by_cached_key(|k| {
                        k.as_str().map_or_else(|| k.to_string(), str::to_owned)
                    });
                }
                for (i, key) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(&opts.item_sep);
                    }
                    if let Some(ks) = key.as_str() {
                        write_json_string(out, ks, ensure_ascii);
                    } else {
                        let ks = key.to_string();
                        write_json_string(out, &ks, ensure_ascii);
                    }
                    out.push_str(&opts.key_sep);
                    let item = val.get_item(&key).unwrap_or(MjValue::UNDEFINED);
                    write_mj_value(out, &item, opts);
                }
            }
            out.push('}');
        }
        ValueKind::Bytes => {
            if let Some(bytes) = val.as_bytes() {
                let s = String::from_utf8_lossy(bytes);
                write_json_string(out, &s, ensure_ascii);
            } else {
                out.push_str("null");
            }
        }
        _ => {
            let s = val.to_string();
            write_json_string(out, &s, ensure_ascii);
        }
    }
}
