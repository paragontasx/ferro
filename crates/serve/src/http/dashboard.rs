//! `GET /dashboard`: the live statistics page (`docs/dashboard.md`).
//!
//! The page is one constant, self-contained HTML file (inline CSS and JS, no external resource),
//! compiled into the binary. It holds no engine data: it reads everything from `/stats` with the
//! key the viewer types, which it keeps in `sessionStorage` only. That is why it is the one route
//! answered without the key (see `is_public_dashboard_shell` in `http/mod.rs`).

use axum::body::Body;
use axum::http::{HeaderValue, Response, header};

/// The page's path.
pub const PATH: &str = "/dashboard";

/// The page itself.
pub const HTML: &str = include_str!("../../assets/dashboard.html");

/// Inline style and script only; the page may fetch from its own origin and nothing else.
pub const CSP: &str = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; \
connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// The page with its headers.
pub fn page() -> Response<Body> {
    let mut resp = Response::new(Body::from(HTML));
    let h = resp.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CSP),
    );
    resp
}
