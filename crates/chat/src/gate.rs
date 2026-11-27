//! Whitespace and stop-string streaming gates.

/// Streaming whitespace trimmer that matches `.trim()` / Python `.strip()` across arbitrary splits.
///
/// Drops leading whitespace in a channel, buffers interior/trailing whitespace until non-whitespace
/// text arrives, and drops any held trailing whitespace on [`WhitespaceGate::finish`] (§8.4).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WhitespaceGate {
    seen_non_ws: bool,
    pending_ws: String,
}

impl WhitespaceGate {
    /// Create a fresh gate at the start of a channel.
    pub fn new() -> Self {
        Self {
            seen_non_ws: false,
            pending_ws: String::new(),
        }
    }

    /// Push the next piece of text and return whatever can safely be emitted now.
    pub fn push(&mut self, piece: &str) -> String {
        if piece.is_empty() {
            return String::new();
        }
        if !self.seen_non_ws {
            let trimmed = piece.trim_start();
            if trimmed.is_empty() {
                return String::new();
            }
            self.seen_non_ws = true;
            let body = trimmed.trim_end();
            let trailing = &trimmed[body.len()..];
            self.pending_ws.push_str(trailing);
            return body.to_owned();
        }

        let body = piece.trim_end();
        if body.is_empty() {
            self.pending_ws.push_str(piece);
            return String::new();
        }

        let trailing = &piece[body.len()..];
        let mut out = String::with_capacity(self.pending_ws.len() + body.len());
        if !self.pending_ws.is_empty() {
            out.push_str(&self.pending_ws);
            self.pending_ws.clear();
        }
        out.push_str(body);
        self.pending_ws.push_str(trailing);
        out
    }

    /// End the channel, discarding any held trailing whitespace.
    pub fn finish(&mut self) {
        self.pending_ws.clear();
    }

    /// Reset the gate to its initial state for a new channel.
    pub fn reset(&mut self) {
        self.seen_non_ws = false;
        self.pending_ws.clear();
    }

    /// True iff at least one non-whitespace character has been emitted.
    pub fn has_emitted(&self) -> bool {
        self.seen_non_ws
    }
}

/// Output of one [`StopGate::push`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StopOutput {
    /// Safe text preceding any held stop prefix or matched stop string.
    pub emit: String,
    /// True once a stop string has matched.
    pub matched: bool,
}

/// Incremental stop-string detector and hold-back gate.
///
/// Holds back the longest suffix that is a proper prefix of any configured stop string.
/// On a match, cuts at the earliest byte offset in the buffered + new text (with the shortest
/// stop winning ties at the same earliest start offset) and returns everything preceding it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StopGate {
    stops: Vec<String>,
    max_stop_len: usize,
    buf: String,
    matched: bool,
    matched_stop: Option<String>,
}

impl StopGate {
    /// Create a stop gate for the given stop strings (empty strings are ignored).
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            buf: String::new(),
            matched: false,
            matched_stop: None,
        }
    }

    /// Push a piece of text through the gate.
    pub fn push(&mut self, piece: &str) -> StopOutput {
        if self.matched {
            return StopOutput {
                emit: String::new(),
                matched: true,
            };
        }
        if self.stops.is_empty() {
            return StopOutput {
                emit: piece.to_owned(),
                matched: false,
            };
        }
        if piece.is_empty() {
            return StopOutput {
                emit: String::new(),
                matched: false,
            };
        }

        self.buf.push_str(piece);

        // Check for a complete match: earliest byte offset wins; shortest stop wins ties (S14).
        let mut best: Option<(usize, usize)> = None; // (start_offset, stop_index)
        for (idx, stop) in self.stops.iter().enumerate() {
            if let Some(pos) = self.buf.find(stop.as_str()) {
                let replace = match best {
                    None => true,
                    Some((best_pos, best_idx)) => {
                        pos < best_pos
                            || (pos == best_pos && stop.len() < self.stops[best_idx].len())
                    }
                };
                if replace {
                    best = Some((pos, idx));
                }
            }
        }

        if let Some((pos, idx)) = best {
            let emit = self.buf[..pos].to_owned();
            self.buf.clear();
            self.matched = true;
            self.matched_stop = Some(self.stops[idx].clone());
            return StopOutput {
                emit,
                matched: true,
            };
        }

        // No complete match: hold back the longest suffix that is a proper prefix of any stop.
        let min_start = self.buf.len().saturating_sub(self.max_stop_len - 1);
        let mut hold_start = self.buf.len();
        for (start, _) in self.buf.char_indices() {
            if start < min_start {
                continue;
            }
            let suffix = &self.buf[start..];
            if self.stops.iter().any(|stop| stop.starts_with(suffix)) {
                hold_start = start;
                break;
            }
        }

        if hold_start == 0 {
            return StopOutput {
                emit: String::new(),
                matched: false,
            };
        }

        let emit = self.buf[..hold_start].to_owned();
        self.buf.drain(..hold_start);
        StopOutput {
            emit,
            matched: false,
        }
    }

    /// Flush any held non-matching tail when generation ends without hitting a stop.
    pub fn finish(&mut self) -> String {
        if self.matched {
            self.buf.clear();
            return String::new();
        }
        std::mem::take(&mut self.buf)
    }

    /// Reset buffered state while keeping the configured stop strings (e.g. across channel changes).
    pub fn reset(&mut self) {
        self.buf.clear();
        self.matched = false;
        self.matched_stop = None;
    }

    /// True iff a stop string has matched.
    pub fn is_matched(&self) -> bool {
        self.matched
    }

    /// The exact stop string that matched (shortest at the earliest offset), if any.
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    /// True iff at least one non-empty stop string is configured.
    pub fn has_stops(&self) -> bool {
        !self.stops.is_empty()
    }
}
