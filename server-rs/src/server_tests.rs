//! Unit tests of server.rs.
use super::*;

#[test]
fn status_lines_follow_flag_then_env_then_terminal() {
    assert!(status_wanted(None, None, true));
    assert!(!status_wanted(None, None, false));
    assert!(!status_wanted(None, Some("0"), true));
    assert!(status_wanted(None, Some("1"), false));
    assert!(!status_wanted(None, Some("off"), true));
    assert!(status_wanted(None, Some(""), true)); // empty: unset
    assert!(status_wanted(Some(true), Some("0"), false));
    assert!(!status_wanted(Some(false), Some("1"), true));
}

#[test]
fn ready_line_says_lossy() {
    let info = |s: Value| json!({ "settings": s }).as_object().unwrap().clone();
    assert_eq!(ready_lossy(&info(json!({"lossy": true, "fast_accept": 2}))), " · LOSSY (relaxed acceptance 2)");
    assert_eq!(ready_lossy(&info(json!({"lossy": true, "fast_accept": 1.5}))), " · LOSSY (relaxed acceptance 1.5)");
    assert_eq!(ready_lossy(&info(json!({"lossy": false, "fast_accept": 0}))), "");
    assert_eq!(ready_lossy(&Map::new()), "");
}

#[test]
fn request_line_format() {
    let resp = json!({"usage": {"prompt_tokens": 16384}, "choices": [{"finish_reason": "stop"}],
        "timings": {"cache_n": 16000, "prompt_n": 384, "prompt_per_second": 2803.4, "predicted_n": 128,
                    "predicted_per_second": 208.24, "draft_n": 100, "draft_n_accepted": 71, "wall_ms": 4213.0}});
    assert_eq!(
        request_line(12, &resp, "mtp2"),
        "#12 prompt 16384 (cache 16000) prefill 2803 t/s · decode 128 @ 208.2 t/s · mtp2 acc 0.71 · stop · 4.2 s"
    );
    // fully cached, no drafting, stopped because the client left
    let resp = json!({"usage": {"prompt_tokens": 39}, "choices": [{"finish_reason": "length"}],
        "timings": {"cache_n": 39, "prompt_n": 0, "predicted_n": 7, "predicted_per_second": 50.0,
                    "cancelled": "client", "wall_ms": 150.0}});
    assert_eq!(request_line(3, &resp, ""), "#3 prompt 39 (cache 39) · decode 7 @ 50.0 t/s · client gone · 0.1 s");
}

struct Fake {
    up: bool,
    tries: usize,
    works: bool,
}
impl EngineUp for Fake {
    fn up(&self) -> bool {
        self.up
    }
    fn restart(&mut self) -> Result<(), String> {
        self.tries += 1;
        self.up = self.works;
        if self.works { Ok(()) } else { Err("no".into()) }
    }
}
const PAUSES: (Duration, Duration) = (Duration::from_secs(1), Duration::from_secs(60));

#[test]
fn a_due_restart_comes_before_queued_jobs() {
    let (tx, rx) = mpsc::channel();
    for i in 0..100 {
        tx.send(i).unwrap();
    }
    let mut e = Fake { up: false, tries: 0, works: true };
    let mut retry = Some((Instant::now() - Duration::from_millis(1), PAUSES.0));
    assert_eq!(next_job_with(&mut e, &rx, &mut retry, PAUSES), Some(0));
    assert_eq!((e.tries, e.up, retry), (1, true, None));
}

#[test]
fn jobs_are_taken_until_the_restart_is_due() {
    let (tx, rx) = mpsc::channel();
    tx.send(7).unwrap();
    let mut e = Fake { up: false, tries: 0, works: true };
    let mut retry = None;
    assert_eq!(next_job_with(&mut e, &rx, &mut retry, PAUSES), Some(7));
    assert_eq!(e.tries, 0);
}

#[test]
fn a_failed_restart_waits_twice_as_long() {
    let (tx, rx) = mpsc::channel();
    for i in 0..3 {
        tx.send(i).unwrap();
    }
    let mut e = Fake { up: false, tries: 0, works: false };
    let mut retry = Some((Instant::now() - Duration::from_millis(1), Duration::from_secs(40)));
    assert_eq!(next_job_with(&mut e, &rx, &mut retry, PAUSES), Some(0));
    assert_eq!(e.tries, 1);
    let (due, pause) = retry.unwrap();
    assert_eq!(pause, PAUSES.1);
    assert!(due > Instant::now() + Duration::from_secs(50));
}
