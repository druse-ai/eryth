//! The worker's prompt caches by client, in secure mode (docs/secure-channel.md): each client has its own, so no lookup
//! can find another's prompts, and the engine's live state never holds more than the client's whose cache is in use.
use super::*;

/// The caches of the clients that are not being served, least recently used first.
#[derive(Default)]
pub(super) struct Parked {
    caches: Vec<(Client, PromptCache)>,
    /// caches made so far: names their snapshots apart
    made: u64,
}

/// What a purge removed.
#[derive(Default, Clone, Copy, serde::Serialize)]
pub struct Purged {
    pub snapshots: usize,
    /// token positions in the snapshots and the live state
    pub tokens: usize,
}

impl Parked {
    /// A new engine holds none of the snapshots.
    pub(super) fn restarted(&mut self, info: &Reply) -> Result<(), EngineErr> {
        self.caches.iter_mut().try_for_each(|(_, c)| c.restarted(info))
    }
}

pub(super) fn counts(c: &PromptCache) -> CacheCounts {
    CacheCounts { totals: c.totals.clone(), snapshots: c.snaps.len(), snapshot_bytes: c.snapshot_bytes() }
}

impl Worker {
    pub(super) fn all_counts(&self) -> HashMap<Client, CacheCounts> {
        let parked = self.parked.caches.iter().map(|(who, c)| (*who, counts(c)));
        parked.chain([(self.client, counts(&self.cache))]).collect()
    }

    /// Have the engine overwrite the live state and its working buffers, and forget the live state here.
    fn wipe_live(&mut self) -> Result<(), EngineErr> {
        let r = self.engine.call("purge", Map::new());
        let held = self.engine.sizes.take().unwrap_or_default();
        self.parked.caches.iter_mut().for_each(|(_, c)| c.apply_sizes(&held));
        self.cache.apply_sizes(&held);
        self.cache.forget_live();
        self.images = Default::default();
        match r?.get("n_tokens").and_then(|v| v.as_u64()) {
            Some(0) => {}
            n => return Err(EngineErr::Error(format!("purge: the engine has {n:?} tokens left"))),
        }
        // a snapshot no cache knows (its drop failed in PromptCache::clear) was this client's
        let known = |name: &String| {
            let caches = self.parked.caches.iter().map(|(_, c)| c).chain([&self.cache]);
            caches.flat_map(|c| &c.snaps).any(|(n, _)| n == name)
        };
        let strays: Vec<String> = held.keys().filter(|n| !known(n)).cloned().collect();
        for name in strays {
            PromptCache::drop_snap(&mut self.engine, &name)?;
        }
        self.engine.sizes = None;
        self.engine.fresh_buffer();
        self.dirty = false;
        Ok(())
    }

    /// Serve `who` from here on: another client's live state is overwritten first, and its cache put away.
    pub(super) fn serve_client(&mut self, who: Client) -> Result<(), EngineErr> {
        if who == self.client {
            return Ok(());
        }
        self.images = Default::default(); // also when a restart of the engine left nothing to wipe there
        if self.dirty {
            if let Err(e) = self.wipe_live() {
                // what the engine still holds is unknown: only its end is a sure purge
                log(&format!("purge failed, ending the engine: {}", quiet(&e)));
                self.engine.kill();
                self.cache.clear(None);
                self.restart_engine()?;
            }
        }
        let i = self.parked.caches.iter().position(|(c, _)| *c == who);
        let next = i.map(|i| self.parked.caches.remove(i).1).unwrap_or_else(|| {
            self.parked.made += 1;
            self.cache.sibling(format!("c{}", self.parked.made))
        });
        let before = std::mem::replace(&mut self.cache, next);
        let before_who = std::mem::replace(&mut self.client, who);
        if before_who != Client::Plain {
            self.parked.caches.push((before_who, before));
        }
        Ok(())
    }

    /// --snapshot-gb is a limit for all clients together. Over it, the client just served gives up its own snapshots
    /// first, all but the newest; then the others do, the one that has been idle longest first.
    pub(super) fn trim(&mut self) -> Result<(), EngineErr> {
        let max = self.cache.max_bytes;
        let total = |w: &Worker| w.all_counts().values().map(|c| c.snapshot_bytes).sum::<u64>();
        while max > 0 && total(self) > max {
            let parked = self.parked.caches.iter_mut().map(|(_, c)| c).find(|c| !c.snaps.is_empty());
            let c = match parked {
                _ if self.cache.snaps.len() > 1 => &mut self.cache,
                Some(c) => c,
                None => break,
            };
            c.drop_oldest(&mut self.engine)?;
        }
        Ok(())
    }

    /// Purge the clients that are due (Secure::due), before any request that waits. The connections of an idle one
    /// close after it, as after its own POST /v1/cache/purge: their buffers may hold its text.
    pub(super) fn purge_due(&mut self) {
        let up = self.ready;
        for who in self.shared.secure.as_ref().map(|s| s.to_purge()).unwrap_or_default() {
            self.purge(Some(who));
            if let Some(s) = &self.shared.secure {
                s.conns.close(crate::secure::Close::AfterReply, |c| *c == who);
            }
        }
        if up && !self.ready {
            // a request may be next: it need not fail for this
            if let Err(e) = self.restart_engine() {
                log(&format!("engine failed to start: {}", quiet(&e)));
            }
        }
    }

    /// Remove everything kept of `who` (None: of everybody), here and in the engine, and return when it is done.
    pub(super) fn purge(&mut self, who: Option<Client>) -> Purged {
        let mut done = Purged::default();
        let mut ok = true;
        let hit = |c: &Client| who.is_none() || who == Some(*c);
        let (gone, stay) = std::mem::take(&mut self.parked.caches).into_iter().partition(|(c, _)| hit(c));
        self.parked.caches = stay;
        let gone: Vec<(Client, PromptCache)> = gone;
        let mut snaps: Vec<_> = gone.into_iter().flat_map(|(_, c)| c.snaps).collect();
        let current = hit(&self.client);
        if current {
            snaps.append(&mut self.cache.snaps);
            done.tokens += self.cache.live.len();
        }
        for (name, s) in &snaps {
            done.snapshots += 1;
            done.tokens += s.ids.len();
            ok &= !self.ready || PromptCache::drop_snap(&mut self.engine, name).is_ok();
        }
        if current {
            if self.ready && self.dirty && ok {
                ok = self.wipe_live().is_ok();
            }
            self.cache.forget_live();
            self.images = Default::default();
            self.cache.totals = Totals::default();
        } else {
            self.cache.sync(&mut self.engine);
        }
        if !ok {
            // next_job starts a new one
            log("purge: the engine did not confirm it, ending the engine");
            self.engine.kill();
            self.ready = false;
            self.cache.clear(None);
            self.parked.caches.clear();
            self.dirty = false;
        }
        if let Some(s) = &self.shared.secure {
            s.purged(who);
        }
        self.publish();
        done
    }
}
