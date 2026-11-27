//! Server-Sent Events: chunk shapes, the usage chunk, keep-alive comments.
//!
//! [`SseBody`] owns the request's event receiver and its cancel guard, so when `hyper` drops the
//! body because the caller went away, the guard cancels the request (§6.7).

use std::collections::VecDeque;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Bytes;
use chat::types::{ApiError, Event, Finish};
use futures_core::Stream;
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::{Instant, Sleep};

use super::RequestLog;
use crate::sched::CancelGuard;
use crate::turn::{TurnEvent, TurnTimings};

/// Which route a chunk belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Completion,
}

/// The fields every chunk of one answer carries.
#[derive(Clone, Debug)]
pub struct ChunkCtx {
    pub id: String,
    pub created: u64,
    pub model: String,
    pub fingerprint: String,
    pub kind: Kind,
}

impl ChunkCtx {
    fn base(&self, choices: Value) -> Value {
        let object = match self.kind {
            Kind::Chat => "chat.completion.chunk",
            Kind::Completion => "text_completion",
        };
        json!({
            "id": self.id,
            "object": object,
            "created": self.created,
            "model": self.model,
            "system_fingerprint": self.fingerprint,
            "choices": choices,
        })
    }

    fn delta(&self, delta: Value, finish: Option<Finish>) -> Value {
        let fr = finish.map_or(Value::Null, |f| Value::String(f.as_str().to_owned()));
        self.base(json!([{"index": 0, "delta": delta, "finish_reason": fr}]))
    }

    fn text(&self, text: &str, finish: Option<Finish>) -> Value {
        let fr = finish.map_or(Value::Null, |f| Value::String(f.as_str().to_owned()));
        self.base(json!([{"index": 0, "text": text, "logprobs": Value::Null, "finish_reason": fr}]))
    }

    /// The first chat chunk, sent as soon as the slot is granted.
    pub fn role(&self) -> Value {
        self.delta(json!({"role": "assistant", "content": ""}), None)
    }

    /// The chunk of one output event (`None` for an event with no chunk).
    pub fn event(&self, ev: &Event) -> Option<Value> {
        match (self.kind, ev) {
            (Kind::Chat, Event::Reasoning(t)) => {
                Some(self.delta(json!({"reasoning_content": t}), None))
            }
            (Kind::Chat, Event::Content(t)) => Some(self.delta(json!({"content": t}), None)),
            (Kind::Chat, Event::ToolCallStart { index, id, name }) => Some(self.delta(
                json!({"tool_calls": [{"index": index, "id": id, "type": "function",
                                       "function": {"name": name, "arguments": ""}}]}),
                None,
            )),
            (Kind::Chat, Event::ToolCallArgs { index, fragment }) => Some(self.delta(
                json!({"tool_calls": [{"index": index, "function": {"arguments": fragment}}]}),
                None,
            )),
            (Kind::Completion, Event::Content(t) | Event::Reasoning(t)) => Some(self.text(t, None)),
            _ => None,
        }
    }

    /// The finish chunk.
    pub fn finish(&self, finish: Finish) -> Value {
        match self.kind {
            Kind::Chat => self.delta(json!({}), Some(finish)),
            Kind::Completion => self.text("", Some(finish)),
        }
    }

    /// The usage chunk: `choices` empty (C5).
    pub fn usage(&self, t: &TurnTimings) -> Value {
        let mut v = self.base(json!([]));
        v["usage"] = usage(t);
        v
    }
}

/// The usage object of §6.4.
pub fn usage(t: &TurnTimings) -> Value {
    json!({
        "prompt_tokens": t.prompt_n,
        "completion_tokens": t.predicted_n,
        "total_tokens": t.prompt_n + t.predicted_n,
        "prompt_tokens_details": {"cached_tokens": t.cached_n},
        "completion_tokens_details": {"reasoning_tokens": t.reasoning_tokens},
        "timings": {
            "prompt_n": t.prompt_n,
            "cached_n": t.cached_n,
            "prompt_ms": t.prompt_ms,
            "predicted_n": t.predicted_n,
            "predicted_ms": t.predicted_ms,
            "draft_n": t.draft_n,
            "draft_accepted_n": t.draft_accepted_n,
        },
    })
}

fn data(v: &Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

/// The streamed body of one request.
pub struct SseBody {
    ctx: ChunkCtx,
    rx: UnboundedReceiver<TurnEvent>,
    guard: Option<CancelGuard>,
    include_usage: bool,
    pending: VecDeque<Bytes>,
    keepalive: Duration,
    timer: Pin<Box<Sleep>>,
    done: bool,
    log: Option<RequestLog>,
}

impl SseBody {
    pub fn new(
        ctx: ChunkCtx,
        rx: UnboundedReceiver<TurnEvent>,
        guard: CancelGuard,
        include_usage: bool,
        keepalive: Duration,
        log: RequestLog,
    ) -> Self {
        let mut pending = VecDeque::new();
        if ctx.kind == Kind::Chat {
            pending.push_back(data(&ctx.role()));
        }
        Self {
            ctx,
            rx,
            guard: Some(guard),
            include_usage,
            pending,
            keepalive,
            timer: Box::pin(tokio::time::sleep(keepalive)),
            done: false,
            log: Some(log),
        }
    }

    fn on_event(&mut self, ev: TurnEvent) {
        match ev {
            TurnEvent::Output(e) => {
                if let Some(v) = self.ctx.event(&e) {
                    self.pending.push_back(data(&v));
                }
            }
            TurnEvent::Done { finish, timings } => {
                self.pending.push_back(data(&self.ctx.finish(finish)));
                if self.include_usage {
                    self.pending.push_back(data(&self.ctx.usage(&timings)));
                }
                self.pending
                    .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                self.finish_ok(finish, &timings);
            }
            TurnEvent::Error(err) => self.finish_err(&err),
        }
    }

    fn finish_ok(&mut self, finish: Finish, timings: &TurnTimings) {
        if let Some(mut g) = self.guard.take() {
            g.disarm();
        }
        if let Some(log) = self.log.take() {
            log.done(finish, timings);
        }
        self.done = true;
    }

    fn finish_err(&mut self, err: &ApiError) {
        self.pending
            .push_back(Bytes::from(super::error::sse_event(err)));
        if let Some(mut g) = self.guard.take() {
            g.disarm();
        }
        if let Some(log) = self.log.take() {
            log.failed(err);
        }
        self.done = true;
    }
}

impl Stream for SseBody {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if let Some(b) = this.pending.pop_front() {
                let next = Instant::now() + this.keepalive;
                this.timer.as_mut().reset(next);
                return Poll::Ready(Some(Ok(b)));
            }
            if this.done {
                return Poll::Ready(None);
            }
            match this.rx.poll_recv(cx) {
                Poll::Ready(Some(ev)) => this.on_event(ev),
                Poll::Ready(None) => {
                    this.finish_err(&ApiError::engine_error("the engine dropped the request"));
                }
                Poll::Pending => {
                    if this.timer.as_mut().poll(cx).is_ready() {
                        let next = Instant::now() + this.keepalive;
                        this.timer.as_mut().reset(next);
                        return Poll::Ready(Some(Ok(Bytes::from_static(b": keepalive\n\n"))));
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}
