//! Request bodies, read within limits: a size, a budget shared by all requests, and a client that keeps sending.

use crate::server::ReqErr;
use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::{Body as _, Incoming};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// the budget is taken in steps of this many bytes
const STEP: usize = 64 << 10;
/// a body must be complete within this many times the timeout, however steadily it trickles
const DEADLINE: u32 = 10;

/// A request body as received, with its share of the budget, which it gives back when dropped.
pub struct Held {
    pub data: Bytes,
    _budget: Option<OwnedSemaphorePermit>,
}

pub struct BodyReader {
    /// bytes of one body: beyond this, HTTP 413
    max: usize,
    /// bytes of all bodies held together, in STEPs: beyond this, HTTP 503
    budget: Arc<Semaphore>,
    /// the longest pause between two pieces of a body
    timeout: Duration,
}

impl BodyReader {
    pub fn new(max: usize, budget: usize, timeout: Duration) -> Self {
        Self { max, budget: Arc::new(Semaphore::new(budget / STEP)), timeout }
    }

    pub async fn read(&self, mut body: Incoming) -> Result<Held, ReqErr> {
        let err = |code, message, etype| ReqErr { code, message, etype };
        let too_large =
            || err(413, format!("request body too large (at most {} bytes)", self.max), "invalid_request_error");
        if body.size_hint().lower() > self.max as u64 {
            return Err(too_large());
        }
        let deadline = tokio::time::Instant::now() + self.timeout * DEADLINE;
        let mut data: Vec<u8> = vec![];
        let mut budget: Option<OwnedSemaphorePermit> = None;
        loop {
            let until = deadline.min(tokio::time::Instant::now() + self.timeout);
            let frame = match tokio::time::timeout_at(until, body.frame()).await {
                Err(_) => return Err(err(408, "timed out reading the request body".into(), "invalid_request_error")),
                Ok(None) => break,
                Ok(Some(Err(e))) => return Err(ReqErr::bad(format!("reading the body: {e}"))),
                Ok(Some(Ok(f))) => f,
            };
            let Ok(chunk) = frame.into_data() else { continue };
            if data.len() + chunk.len() > self.max {
                return Err(too_large());
            }
            let have = budget.as_ref().map_or(0, |b| b.num_permits());
            let need = (data.len() + chunk.len()).div_ceil(STEP);
            if need > have {
                let Ok(more) = self.budget.clone().try_acquire_many_owned((need - have) as u32) else {
                    return Err(err(503, "server busy: too many large requests waiting".into(), "unavailable_error"));
                };
                match budget.as_mut() {
                    Some(b) => b.merge(more),
                    None => budget = Some(more),
                }
            }
            data.extend_from_slice(&chunk);
        }
        data.shrink_to_fit();
        Ok(Held { data: Bytes::from(data), _budget: budget })
    }
}
