//! Named intermediates of a twin run, flattened row-major with the token axis first, appended call after call
//! (so a run token by token holds the same layout as one chunk). Names follow the fixture: `v<visit>.<name>` or
//! `top.<name>`.

use std::collections::BTreeMap;

#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub values: BTreeMap<String, Vec<f32>>,
}

impl Trace {
    /// Appends rows `[t][..]`.
    pub fn push_rows(&mut self, name: &str, rows: &[Vec<f64>]) {
        let e = self.values.entry(name.to_string()).or_default();
        e.extend(rows.iter().flatten().map(|&v| v as f32));
    }

    /// Appends rows `[t][i][..]`.
    pub fn push_nested(&mut self, name: &str, rows: &[Vec<Vec<f64>>]) {
        let e = self.values.entry(name.to_string()).or_default();
        e.extend(rows.iter().flatten().flatten().map(|&v| v as f32));
    }

    /// Replaces `name` with `rows`.
    pub fn set(&mut self, name: &str, rows: &[Vec<f64>]) {
        self.values.insert(
            name.to_string(),
            rows.iter().flatten().map(|&v| v as f32).collect(),
        );
    }

    pub fn get(&self, name: &str) -> Option<&[f32]> {
        self.values.get(name).map(Vec::as_slice)
    }
}
