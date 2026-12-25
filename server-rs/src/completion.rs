//! Chat completion on the engine worker.
use super::*;

impl Worker {
    // ---- one request ----

    /// `complete` with the client's own prompt cache.
    pub(super) fn complete_for(
        &mut self,
        who: Client,
        body: &Map<String, Value>,
        cancel: &AtomicBool,
        stream: Option<StreamCtx>,
    ) -> Result<Value, ReqErr> {
        if self.ready {
            self.serve_client(who)?;
        }
        let r = self.complete(body, cancel, stream);
        self.dirty = true; // not earlier: it may have restarted the engine, and then run on the new one
        if let Err(e) = self.trim() {
            log(&format!("dropping a snapshot failed: {}", quiet(&e)));
        }
        r
    }

    /// One chat completion; `stream`: send deltas to a streaming handler as they are generated. `cancel` is set when
    /// the client goes away: the work stops at the next prefill piece or token.
    fn too_long(&self, tokens: String) -> ReqErr {
        // llama-server's wording, so clients that detect context overflow there detect it here
        let message = format!(
            "the request exceeds the available context size ({tokens} tokens, n_ctx {}), try increasing it",
            self.ctx
        );
        ReqErr { code: 400, message, etype: "exceed_context_size_error" }
    }

    pub(super) fn complete(
        &mut self,
        body: &Map<String, Value>,
        cancel: &AtomicBool,
        stream: Option<StreamCtx>,
    ) -> Result<Value, ReqErr> {
        let gone = || cancel.load(Ordering::SeqCst);
        // between the steps before prefill too: each can take seconds for a large request
        let check_gone = || if gone() { Err(ReqErr::internal("ClientGone: gone before prefill")) } else { Ok(()) };
        if !self.ready {
            return Err(ReqErr { code: 503, message: "Loading model".into(), etype: "unavailable_error" });
        }
        let t_start = Instant::now();
        check_gone()?;
        let msgs = match body.get("messages") {
            Some(Value::Array(m)) if !m.is_empty() => m,
            _ => return Err(ReqErr::bad("messages must be a non-empty list")),
        };
        let Checked { samp, req_max, stops } =
            check(body, &self.fmt.gen_config, self.a.spec.unwrap_or(0), self.a.mtp.unwrap_or(0))?;
        let mut tools = body.get("tools").filter(|t| py::truthy(t));
        if body.get("tool_choice") == Some(&json!("none")) {
            tools = None; // the model sees no tools and no output becomes a tool call
        }
        let mut kw = chat::template_kwargs(body, self.fmt.dialect).map_err(ReqErr::bad)?;
        let format = crate::constraint::request(body, &mut kw, !stops.is_empty())
            .map_err(ReqErr::bad)?;
        if format.is_some() {
            let capability = if self.fmt.dialect == Dialect::Qwen { "qwen_json" } else { "glimmer_json" };
            if self.info.get(capability) != Some(&Value::Bool(true)) {
                return Err(ReqErr::bad("engine lacks JSON decoding for this model"));
            }
            // Tool markup inside a JSON string is data, including in streamed answers.
            tools = None;
        }
        let mut urls = vec![];
        let mut norm = chat::normalize_messages(msgs, self.fmt.dialect, self.takes_images().then_some(&mut urls))
            .map_err(|e| ReqErr::bad(e.0))?;
        if format.is_some() && self.fmt.dialect == Dialect::Qwen {
            crate::constraint::qwen_prompt(&mut norm, &mut kw);
        }
        let text = self.fmt.render(&Value::Array(norm), tools, true, &kw).map_err(|e| ReqErr::bad(e.0))?;
        let text = match &self.vision {
            Some(c) if !urls.is_empty() => c.mark(text),
            _ => text,
        };
        let t_render = Instant::now();
        check_gone()?;
        // a text that is far too long is not tokenized at all; one of up to 4 bytes per token is no trouble either way
        if text.len() as i64 / 4 >= self.ctx {
            let n = self.fmt.min_tokens(&text);
            if n as i64 >= self.ctx {
                return Err(self.too_long(format!("at least {n}")));
            }
        }
        let ids = self.fmt.encode(&text).map_err(ReqErr::internal)?;
        let t_tok = Instant::now();
        check_gone()?;
        let images = match &self.vision {
            Some(c) if !urls.is_empty() => self.images.load(&urls, c, &gone).map_err(ReqErr::bad)?,
            _ => vec![],
        };
        drop(urls);
        let t_img = Instant::now();
        let n_images = images.len();
        let input = vision::Prompt::new(ids, images, self.vision.as_ref()).map_err(ReqErr::bad)?;
        let prompt = &input.ids;
        if prompt.len() as i64 >= self.ctx {
            return Err(self.too_long(prompt.len().to_string()));
        }
        let room = self.ctx - prompt.len() as i64;
        let max_tokens = req_max.map(|m| m.min(room)).unwrap_or(room);
        let mut gen_fields = obj(json!({"max_tokens": max_tokens, "stop_ids": self.fmt.stop_ids}));
        gen_fields.extend(samp);
        if let Some(format) = format {
            gen_fields.insert("response_format".into(), format);
        }
        // the preset's drafter; an engine without presets (no settings in its info) decodes plainly
        if !self.a.draft_flags()
            && self.info.get("settings").is_some_and(|v| v.is_object())
            && self.info.get("preset") != Some(&json!("none"))
        {
            gen_fields.insert("draft".into(), json!("preset"));
        }

        let (dl, thinking) = (self.fmt.dialect, chat::thinking_on(&kw, self.fmt.dialect));
        let is_stream = stream.is_some();
        let mut st = match stream {
            Some(ctx) => Some(Stream::new(Some(ctx), dl, thinking, tools, body.get("stop"))),
            // non-streaming with stop strings: stream from the engine anyway, to stop it at the stop string
            None if !stops.is_empty() && self.engine_streams != Some(false) => {
                Some(Stream::new(None, dl, thinking, tools, body.get("stop")))
            }
            None => None,
        };
        let mut result = None;
        for attempt in 0..2 {
            // an error, and whether the engine's state may be the cause: then start over from an empty one
            let r = match self.cache.load(&mut self.engine, &input, &gone) {
                Err(e) => Err((e, true)),
                // gone during prefill: the live state is the part of the prompt that is in, as cached
                Ok(None) => return Err(ReqErr::internal("ClientGone: gone during prefill")),
                Ok(Some(_)) if gone() => return Err(ReqErr::internal("ClientGone: gone during prefill")),
                Ok(Some(load)) => {
                    let mut f = gen_fields.clone();
                    let g = if st.is_none() && self.engine_streams == Some(false) {
                        self.engine.call("generate", f)
                    } else {
                        // token events also for a plain request: it can be stopped when its client goes away
                        f.insert("stream".into(), Value::Bool(true));
                        let fmt = &self.fmt;
                        self.engine.call_stream("generate", f, &mut |ev| {
                            st.as_mut().is_some_and(|st| st.on_event(fmt, ev)) || gone()
                        })
                    };
                    // the engine refuses a request it does not like before it touches its state
                    g.map(|g| (load, g)).map_err(|e| {
                        let state = matches!(&e, EngineErr::Error(m) if m.contains("empty state"));
                        (e, state)
                    })
                }
            };
            let streamed = st.as_ref().map(|s| s.started).unwrap_or(false); // tokens went out: cannot start over
            match r {
                Ok(x) => {
                    result = Some(x);
                    break;
                }
                Err((EngineErr::Died(msg), _)) => {
                    self.restart_engine()?;
                    if attempt == 1 || streamed {
                        return Err(EngineErr::Died(msg).into());
                    }
                }
                Err((EngineErr::Error(msg), false)) => return Err(EngineErr::Error(msg).into()), // the cache is fine
                Err((EngineErr::Error(msg), true)) => {
                    // e.g. a snapshot the engine no longer has: start clean once
                    log(&format!("engine error, retrying from an empty state: {}", quiet(&msg)));
                    self.cache.clear(Some(&mut self.engine));
                    if attempt == 1 || streamed {
                        return Err(EngineErr::Error(msg).into());
                    }
                }
            }
            if let Some(s) = st.as_mut() {
                s.reset(); // nothing went out: the retry starts a fresh stream
            }
        }
        let (load, gen) = result.expect("loop returns or breaks");
        let ids: Vec<u32> = gen
            .get("ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect())
            .ok_or_else(|| ReqErr::internal("KeyError: 'ids'"))?;
        self.cache.generated(
            &mut self.engine,
            &ids,
            gen.get("n_tokens").and_then(|v| v.as_u64()).map(|n| n as usize),
        )?;
        if let Some(e) = st.as_mut().and_then(|s| s.err.take()) {
            return Err(ReqErr::internal(e));
        }
        if let Some(s) = &st {
            if !ids.is_empty() && s.n_events == 0 && self.engine_streams != Some(false) {
                log("engine sent no token events: it does not stream (protocol v0); answers are sent whole");
                self.engine_streams = Some(false);
            }
        }
        let hit_stop = ids.last().map(|t| self.fmt.stop_ids.contains(t)).unwrap_or(false);
        let out_ids = if hit_stop { &ids[..ids.len() - 1] } else { &ids[..] };
        let engine_stop = gen.get("finish") == Some(&json!("stop")) || hit_stop;
        let mut n_emitted = ids.len();
        let (out_text, p, stopped_on_str) = if !is_stream {
            let mut out_text = self.fmt.decode(out_ids).map_err(ReqErr::internal)?;
            let cut = chat::find_stop(&out_text, &stops, 0);
            if let Some(j) = cut {
                out_text.truncate(j);
                // find the token that completed the stop string
                let s = st.get_or_insert_with(|| Stream::new(None, dl, thinking, tools, body.get("stop")));
                let rest = ids[s.n_ids.min(ids.len())..].to_vec();
                s.add(&self.fmt, &rest, false);
                if let Some(e) = s.err.take() {
                    return Err(ReqErr::internal(e));
                }
                n_emitted = s.n_emitted;
            }
            let finished = engine_stop || cut.is_some();
            let p = chat::parse_output(dl, &out_text, thinking, tools, finished);
            (out_text, p, cut.is_some())
        } else {
            let s = st.as_mut().unwrap();
            let (p, stopped) = s.finish(&self.fmt, &ids, out_ids, engine_stop).map_err(ReqErr::internal)?;
            n_emitted = s.n_emitted;
            (s.parser.raw.clone(), p, stopped)
        };
        let finished = engine_stop || stopped_on_str;
        let finish = if !p.calls.is_empty() {
            "tool_calls"
        } else if finished {
            "stop"
        } else {
            "length"
        };
        let mut msg = obj(json!({"role": "assistant", "content": p.content}));
        if let Some(r) = &p.reasoning {
            msg.insert("reasoning_content".into(), json!(r));
        }
        if !p.calls.is_empty() {
            msg.insert("tool_calls".into(), Value::Array(p.calls.clone()));
        }
        let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let (pn, pms) = (load.prompt_n, load.prompt_ms);
        let dn = gen.get("predicted_n").and_then(|v| v.as_i64()).unwrap_or(ids.len() as i64);
        let dms = gen.get("predicted_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let per = |n: i64, ms: f64| if n != 0 { ms / n as f64 } else { 0.0 };
        let rate = |n: i64, ms: f64| if ms != 0.0 { n as f64 / ms * 1000.0 } else { 0.0 };
        let timings = json!({
            "cache_n": load.cache_n, "prompt_n": pn, "prompt_ms": pms,
            "prompt_per_token_ms": per(pn, pms), "prompt_per_second": rate(pn, pms),
            "predicted_n": dn, "predicted_ms": dms,
            "predicted_per_token_ms": per(dn, dms), "predicted_per_second": rate(dn, dms),
            // server-side extras
            "cache_source": if private() && load.source.starts_with('c') { "snapshot" } else { &load.source },
            "cache_ms": round1(load.cache_ms),
            "render_ms": round1((t_render - t_start).as_secs_f64() * 1000.0),
            "tokenize_ms": round1((t_tok - t_render).as_secs_f64() * 1000.0),
            "snapshot_bytes": self.cache.snapshot_bytes(), "wall_ms": round1(wall_ms),
        });
        let mut timings = timings;
        let t = timings.as_object_mut().unwrap();
        if n_images > 0 {
            // images in the prompt and their tokens; those not cached: how many went through the tower, and its time
            t.insert("image_n".into(), json!(n_images));
            t.insert("image_tokens".into(), json!(input.images.iter().map(|(s, e, _)| e - s).sum::<usize>()));
            t.insert("image_decode_ms".into(), json!(round1((t_img - t_tok).as_secs_f64() * 1000.0)));
            t.insert("image_encoded_n".into(), json!(load.image_n));
            t.insert("image_encode_ms".into(), json!(round1(load.image_ms)));
        }
        let draft = gen.get("draft").and_then(|v| v.as_str()); // what drafted: mtp, dflash, lookup or none
        if let Some(d) = draft {
            t.insert("draft".into(), json!(d));
        }
        if self.a.spec.unwrap_or(0) != 0
            || self.a.mtp.unwrap_or(0) != 0
            || draft.is_some_and(|d| d != "none")
            || gen.get("spec_drafted").and_then(|v| v.as_i64()).unwrap_or(0) > 0
        {
            // speculative decoding (llama-server's names): drafted tokens and how many of them were kept
            t.insert("draft_n".into(), json!(gen.get("spec_drafted").and_then(|v| v.as_i64()).unwrap_or(0)));
            t.insert("draft_n_accepted".into(), json!(gen.get("spec_accepted").and_then(|v| v.as_i64()).unwrap_or(0)));
        }
        if let (true, Some(st)) = (is_stream, &st) {
            // time to the first generated token (request arrival -> its event), and decode speed as the client saw
            // it: tokens after the first over the time since the first. Only from real token events: an engine that
            // does not stream sends everything at the end, which says nothing about either (null).
            t.insert("engine_streamed".into(), json!(st.n_events > 0 || ids.is_empty()));
            t.insert("ttft_ms".into(), json!(st.t_first.map(|f| round1((f - t_start).as_secs_f64() * 1000.0))));
            let rate = st.t_first.and_then(|f| {
                let dt = f.elapsed().as_secs_f64();
                (st.n_event_ids > 1 && dt > 0.0).then(|| ((st.n_event_ids - 1) as f64 / dt * 100.0).round() / 100.0)
            });
            t.insert("stream_per_second".into(), json!(rate));
            t.insert("stream_deltas".into(), json!(st.n_deltas));
        }
        if gen.get("cancelled") == Some(&Value::Bool(true)) {
            let backlog = st.as_ref().map(|s| s.backlog).unwrap_or(false);
            let why = if stopped_on_str {
                "stop_string"
            } else if backlog {
                "backlog"
            } else {
                "client"
            };
            t.insert("cancelled".into(), json!(why));
        }
        if n_emitted != ids.len() {
            // computed after the stop string, not part of the answer
            t.insert("discarded_n".into(), json!(ids.len() - n_emitted));
        }
        if let Some(s) = st.as_mut() {
            s.start(); // nothing streamed (no token): the 200 goes out with the reply
        }
        let n_calls = p.calls.len();
        let resp = json!({
            "id": st.as_ref().map(|s| s.id.clone()).unwrap_or_else(|| format!("chatcmpl-{}", chat::random_hex(12))),
            "object": "chat.completion",
            "created": st.as_ref().map(|s| s.created).unwrap_or(now_s() as i64), "model": self.shared.model_id, "system_fingerprint": "eryth",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt.len(), "completion_tokens": n_emitted,
                      "total_tokens": prompt.len() + n_emitted,
                      "prompt_tokens_details": {"cached_tokens": load.cache_n}},
            "timings": timings,
        });
        if self.a.test_hooks {
            self.last =
                json!({"prompt_ids": prompt, "prompt_text": text, "gen": gen, "load": load, "out_text": out_text});
        }
        if let Some(f) = self.stats_log.as_mut() {
            let mut row = obj(json!({"t": (now_s() * 100.0).round() / 100.0, "prompt_tokens": prompt.len(),
                                     "completion_tokens": n_emitted, "finish": finish, "tool_calls": n_calls,
                                     "preset": self.info.get("preset")}));
            row.extend(obj(timings.clone()));
            let _ = writeln!(f, "{}", Value::Object(row));
            let _ = f.flush();
        }
        Ok(resp)
    }
}
