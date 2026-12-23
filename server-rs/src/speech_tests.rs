//! Unit tests of speech.rs: a request that ends early must not leave its output in the engine's pipe.
use super::*;

/// `serve` as the speech engine speaks it: a synthesize request streams five audio events holding its seed, then its
/// reply. "bad": N sends a line that is not JSON after N events.
const ENGINE: &str = r#"
import base64, json, os, struct, sys
say = lambda v: print(v if isinstance(v, str) else json.dumps(v), flush=True)
for line in sys.stdin:
    q = json.loads(line)
    if q["cmd"] == "info":
        say({"ok": True, "sample_rate": 24000, "pid": os.getpid()})
    elif q["cmd"] == "synthesize":
        for i in range(5):
            if q.get("bad") == i:
                say("not json")
            say({"event": "audio", "f32_b64": base64.b64encode(struct.pack("<f", q["seed"])).decode()})
        say({"ok": True, "stop": "eos"})
    else:
        say({"ok": True})
"#;

fn engine() -> TtsEngine {
    let cmd = ["python3", "-c", ENGINE].map(String::from).to_vec();
    TtsEngine::new(cmd, "unused".into(), "auto".into(), vec![])
}

fn pid(e: &mut TtsEngine) -> u64 {
    e.ensure_ready().unwrap();
    e.send_sync(&json!({"cmd": "info"})).unwrap()["pid"].as_u64().unwrap()
}

/// The samples a request gets; `take`: on_pcm fails after that many (the client left between two chunks).
fn speak(e: &mut TtsEngine, req: Value, take: usize) -> (Vec<f32>, Result<(), String>) {
    let mut got = vec![];
    let r = e.synthesize_segment(&req, true, &AtomicBool::new(false), |pcm| {
        if got.len() == take {
            return Err("client disconnected".into());
        }
        got.extend_from_slice(pcm);
        Ok(())
    });
    (got, r)
}

#[test]
fn client_that_leaves_does_not_pass_its_audio_on() {
    let mut e = engine();
    let before = pid(&mut e);
    let (got, r) = speak(&mut e, json!({"cmd": "synthesize", "seed": 1}), 2);
    assert_eq!((got, r), (vec![1.0; 2], Err("client disconnected".to_string())));
    for seed in [2, 3] {
        let (got, r) = speak(&mut e, json!({"cmd": "synthesize", "seed": seed}), 99);
        assert_eq!((got, r), (vec![seed as f32; 5], Ok(())));
    }
    assert_eq!(pid(&mut e), before, "a client that leaves must not cost an engine restart");
}

#[test]
fn unreadable_reply_restarts_the_engine() {
    let mut e = engine();
    let before = pid(&mut e);
    let (got, r) = speak(&mut e, json!({"cmd": "synthesize", "seed": 1, "bad": 3}), 99);
    assert_eq!(got, vec![1.0; 3]);
    assert!(r.unwrap_err().contains("bad engine JSON"));
    let (got, r) = speak(&mut e, json!({"cmd": "synthesize", "seed": 2}), 99);
    assert_eq!((got, r), (vec![2.0; 5], Ok(())));
    assert_ne!(pid(&mut e), before);
}

#[test]
fn refusal_names_the_clip_without_its_folder() {
    let req = json!({"ref_audio_path": "/srv/voices/a.wav"});
    let reply = json!({"ok": false, "error": "not a RIFF/WAVE file: /srv/voices/a.wav"});
    assert_eq!(refusal(&req, &reply), "not a RIFF/WAVE file: a.wav");
}
