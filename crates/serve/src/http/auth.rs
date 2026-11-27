//! Bearer API key check.
//!
//! With `--api-key-env` every route needs `Authorization: Bearer <key>`, the scheme word in any
//! case, loopback included. The comparison takes the same time whatever the input
//! ([`ApiKey::ct_eq`]). The key is never logged or echoed.

use axum::http::{HeaderMap, header};

use crate::cli::ApiKey;

/// True when no key is configured, or the request carries the right one.
pub fn authorized(key: Option<&ApiKey>, headers: &HeaderMap) -> bool {
    let Some(key) = key else {
        return true;
    };
    let Some(value) = headers.get(header::AUTHORIZATION) else {
        // Compare against nothing anyway so a missing header costs the same.
        let _ = key.ct_eq(b"");
        return false;
    };
    let raw = value.as_bytes();
    let (scheme, rest) = match raw.iter().position(|&b| b == b' ') {
        Some(i) => (&raw[..i], &raw[i + 1..]),
        None => (raw, &raw[raw.len()..]),
    };
    let scheme_ok = scheme.eq_ignore_ascii_case(b"bearer");
    let token = trim_ascii(rest);
    let key_ok = key.ct_eq(token);
    scheme_ok & key_ok
}

fn trim_ascii(b: &[u8]) -> &[u8] {
    let start = b.iter().position(|c| *c != b' ').unwrap_or(b.len());
    let end = b.iter().rposition(|c| *c != b' ').map_or(start, |i| i + 1);
    &b[start..end.max(start)]
}
