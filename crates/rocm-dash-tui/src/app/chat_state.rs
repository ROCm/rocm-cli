// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Chat-endpoint liveness folds two sources into one rule
//! ([`AppState::chat_endpoint_health`]): what the managed-instance registry
//! reports, and the answer to asking the endpoint itself, which is what
//! decides for an endpoint the registry never registered. The
//! asking happens in `event_loop`; everything here stays I/O-free.
//!
//! A further `impl AppState` block of the reducer in `app/mod.rs`. The chat-config
//! and agent-factory free functions this state calls into are in `app/chat.rs`.

use rocm_dash_core::metrics::InstanceStatus;

use super::{
    AppState, ChatConsent, ChatEndpointHealth, ChatEndpointRebuild, ChatProbe, ChatProvider,
    ChatRole, ChatTurn, SlashOutcome,
};

/// Shown instead of dispatching a message the backing endpoint cannot answer.
///
/// Names both recovery paths, since neither is discoverable from the tab. Says
/// the tab picks a restart up by itself because it does — the endpoint is asked
/// again while this holds (`recheck_unanswered_chat_endpoint`), so advice to start
/// the model again is advice that works without a further gesture.
pub(crate) const ENDPOINT_DOWN_MSG: &str = "the model backing this chat is no longer being served — start it again and this \
     tab will pick it up, or use `/detect` to switch to another local engine \
     (`/provider` switches to a cloud backend)";

/// How long to wait between asking a silent endpoint whether it is back.
///
/// Only ever runs while the Chat tab is open *and* the endpoint is already
/// known silent, so the steady state costs nothing: a healthy chat is asked
/// once on arrival and never again.
pub(super) const ENDPOINT_RECHECK: std::time::Duration = std::time::Duration::from_secs(5);

/// The cadence has to outlast the question it re-asks, or
/// [`AppState::recheck_unanswered_chat_endpoint`] would drop the in-flight
/// latch on a question that is still legitimately outstanding and send a second
/// one beside it. Held here rather than left to the two literals agreeing by
/// luck: they are in different modules and either can be tuned alone.
const _: () = assert!(
    super::chat::MODELS_TIMEOUT.as_secs() < ENDPOINT_RECHECK.as_secs(),
    "a liveness question must time out before the recheck that replaces it"
);

impl AppState {
    /// The loopback port of the chat endpoint, when it is one a managed
    /// instance could be serving.
    ///
    /// `None` for a remote endpoint, and for any endpoint reached through a
    /// provider other than `Local` — `/provider anthropic` leaves `chat_llm`
    /// pointing at the local URL it replaced, so the provider has to be checked
    /// too or a stopped local service would block a cloud chat that never
    /// touched it.
    ///
    /// Gated on [`may_be_loopback_host`](crate::llm::may_be_loopback_host), not
    /// [`is_loopback_host`](crate::llm::is_loopback_host), because this consumer
    /// fails in the same direction as the credential rule rather than the
    /// probe's. Returning `None` here makes
    /// [`registered_endpoint_health`](Self::registered_endpoint_health) answer
    /// `Serving` unconditionally, so a host this misses is one the registry
    /// stops watching — and `is_local_http_endpoint` shares the strict parse, so
    /// the probe does not cover it either. A shorthand spelling
    /// (`http://127.1:8000/v1`) would then have *both* liveness mechanisms off
    /// and show a usable chat over a stopped model: exactly the defect this
    /// module exists to remove. Over-including costs nothing in return — this
    /// only looks up a port in the local registry and sends no request — and
    /// `may_be_loopback_host` never widens a registrable name into an address.
    fn chat_endpoint_port(&self) -> Option<u16> {
        if self.active_provider != ChatProvider::Local {
            return None;
        }
        let base_url = &self.chat_llm.as_ref()?.base_url;
        // Reuse the crate's authority parser: it strips the brackets from an
        // IPv6 loopback (`http://[::1]:8000` → host `::1`) that a hand-rolled
        // `rsplit(':')` would mangle, and defaults the port from the scheme.
        let (host, port) = crate::llm::parse_host_port(base_url)?;
        crate::llm::may_be_loopback_host(&host).then_some(port)
    }

    /// What the registry says about the managed instance on the chat
    /// endpoint's port, or `None` when there is no such instance — or no port
    /// worth watching.
    ///
    /// Split out of
    /// [`registered_endpoint_health`](Self::registered_endpoint_health) because
    /// the liveness bookkeeping has to tell "nothing there" from "there, and
    /// reporting something", which that function's `chat_endpoint_managed`
    /// latch deliberately collapses.
    fn instance_health_on_chat_port(&self) -> Option<ChatEndpointHealth> {
        let port = self.chat_endpoint_port()?;
        let inst = self.instances.values().find(|i| i.port == Some(port))?;
        Some(match inst.status {
            InstanceStatus::Ready | InstanceStatus::Running | InstanceStatus::Unknown => {
                ChatEndpointHealth::Serving
            }
            InstanceStatus::Starting { .. } => ChatEndpointHealth::Starting,
            InstanceStatus::Stopped => ChatEndpointHealth::Stopped,
            InstanceStatus::Error => ChatEndpointHealth::Failed,
        })
    }

    /// What the managed-instance registry says about the chat endpoint.
    ///
    /// Blind to any endpoint it never registered — see
    /// [`chat_endpoint_health`](Self::chat_endpoint_health), which folds in the
    /// liveness answer covering those.
    fn registered_endpoint_health(&self) -> ChatEndpointHealth {
        if self.chat_endpoint_port().is_none() {
            return ChatEndpointHealth::Serving;
        }
        match self.instance_health_on_chat_port() {
            Some(health) => health,
            // Nothing on that port. That is only a verdict for an endpoint we
            // once saw registered; otherwise it is an engine we never tracked.
            None if self.chat_endpoint_managed => ChatEndpointHealth::Stopped,
            None => ChatEndpointHealth::Serving,
        }
    }

    /// Whether the endpoint backing the chat can answer a request.
    ///
    /// I/O-free, so the reducer and the renderer can share one liveness rule
    /// rather than each carrying its own. The request behind [`ChatProbe`] is
    /// made in `event_loop`; this only reads the verdict it left.
    ///
    /// The registry wins wherever it has an opinion. A liveness verdict can
    /// only turn `Serving` into `Stopped`, never overrule `Starting` or
    /// `Failed`: asking for the model list cannot tell an endpoint still coming
    /// up from one that is gone, and downgrading `Starting` would turn a wait
    /// the dashboard knows is temporary into an error.
    ///
    /// The verdict is read under the same provider check that decides whether
    /// to take one, so a `/provider` switch cannot carry a dead local endpoint
    /// over onto the cloud backend that replaced it.
    pub fn chat_endpoint_health(&self) -> ChatEndpointHealth {
        let registered = self.registered_endpoint_health();
        if self.active_provider == ChatProvider::Local
            && registered == ChatEndpointHealth::Serving
            && self.chat_probe == ChatProbe::Down
        {
            return ChatEndpointHealth::Stopped;
        }
        registered
    }

    /// Ask the chat endpoint whether it still serves a model.
    ///
    /// Raises the one-shot `chat_probe_dispatch` edge so `event_loop` makes the
    /// request off the reducer. I/O-free.
    ///
    /// Scoped to an accepted local endpoint that is an HTTP one. A cloud
    /// provider is never asked: `chat_llm` keeps pointing at the local URL a
    /// `/provider` switch replaced, so without the provider check a stopped
    /// local service would report a cloud chat dead. Before consent there is
    /// nothing to check either — the gate runs its own detection, and no
    /// message has been sent. And a backend whose `base_url` is not an HTTP
    /// endpoint at all — the offline demo agent's `mock://offline-demo` — has
    /// no server to ask, so a request to it could only ever fail and be read
    /// as its model having stopped.
    ///
    /// And the endpoint has to be on this machine. The request carries no
    /// credential — see [`set_chat_probe_result`](Self::set_chat_probe_result)
    /// for why — so asking a remote gateway the user pointed the `Local` slot
    /// at would send it unsolicited, unauthenticated traffic on every Chat-tab
    /// arrival and every [`ENDPOINT_RECHECK`] while it read as silent. That is
    /// somebody else's server, possibly metered or monitored, and widening the
    /// dashboard's outbound reach is not something this check needs. A remote
    /// endpoint is therefore left to the registry's account of it, exactly as
    /// [`chat_endpoint_port`](Self::chat_endpoint_port) already scopes the
    /// registry side to loopback — though with the wider
    /// [`may_be_loopback_host`](crate::llm::may_be_loopback_host), since that
    /// side sends nothing and so may be generous where this one may not.
    fn ask_whether_endpoint_serves(&mut self) {
        if self.chat_probing
            || self.active_provider != ChatProvider::Local
            || self.chat_consent != ChatConsent::Accepted
            || !self
                .chat_llm
                .as_ref()
                .is_some_and(|c| crate::llm::is_local_http_endpoint(&c.base_url))
        {
            return;
        }
        self.chat_probing = true;
        self.chat_probe_dispatch = true;
    }

    /// Ask on arrival at the Chat tab.
    pub fn on_chat_tab_entered(&mut self) {
        self.ask_whether_endpoint_serves();
    }

    /// Ask again once a `/provider` switch has settled back on `Local`.
    ///
    /// The switch discards the verdict it was carrying
    /// ([`forget_chat_probe`](Self::forget_chat_probe)), and no other *edge*
    /// asks while the user stays on the Chat tab:
    /// [`on_chat_tab_entered`](Self::on_chat_tab_entered) needs an arrival they
    /// never make. Left unasked the verdict stays `Unknown`,
    /// [`chat_endpoint_health`](Self::chat_endpoint_health) falls through to a
    /// registry that reports `Serving` for any endpoint it never tracked, and a
    /// message to a dead local engine is dispatched for real — the raw
    /// transport error the liveness check exists to replace.
    ///
    /// [`recheck_unanswered_chat_endpoint`](Self::recheck_unanswered_chat_endpoint)
    /// would now reach that `Unknown` too, so this is no longer the only thing
    /// standing between the switch and a silent dead endpoint — but it is the
    /// difference between asking now and asking up to one [`ENDPOINT_RECHECK`]
    /// later, and the user may send a message in that window. The cadence is
    /// the safety net; this is the answer.
    pub(crate) fn on_local_provider_restored(&mut self) {
        self.ask_whether_endpoint_serves();
    }

    /// Ask again while the endpoint has not answered.
    ///
    /// Without this the verdict latches: it is written only when asked, and
    /// arriving at the tab is the only thing that asks, so an endpoint that
    /// came back stayed reported stopped until the user happened to leave the
    /// tab and return — a gesture nothing tells them about, while
    /// [`ENDPOINT_DOWN_MSG`] tells them to start the model again. The commonest
    /// case is not a restart at all: open Chat while a model is still loading,
    /// and it cannot answer yet.
    ///
    /// `Unknown` is covered as well as `Down`, and that is the half that is not
    /// about recovery. Everything else that asks is an *edge* — a tab arrival,
    /// consent, a provider restored, the registry contradicting a verdict — and
    /// an edge raises a question into `event_loop` rather than returning an
    /// answer. A question that does not come back therefore leaves the verdict
    /// at `Unknown`, where
    /// [`chat_endpoint_health`](Self::chat_endpoint_health) falls through to a
    /// registry that reports `Serving` for any endpoint it never tracked: a
    /// chat that reads usable over an endpoint nothing has vouched for, which
    /// is the defect this module exists to remove. Gated on `Down` alone that
    /// state was terminal for as long as the user stayed on the tab, because
    /// the one cadence that re-asks was gated on the very verdict that had just
    /// been dropped — [`forget_chat_probe`](Self::forget_chat_probe) is reached
    /// from [`refresh_chat_endpoint_health`](Self::refresh_chat_endpoint_health)
    /// on an ordinary registry snapshot, so it is not an exotic path.
    ///
    /// `Alive` is still never re-asked, so the steady state of a healthy chat
    /// costs nothing: it is asked once on arrival and never again.
    /// `event_loop` paces the calls; this only decides whether there is
    /// anything to ask about.
    ///
    /// The in-flight latch is dropped first, and only here. `chat_probing`
    /// stops a second question going out while one is outstanding and is
    /// cleared by the answer, so a question nothing answers leaves it set and
    /// [`ask_whether_endpoint_serves`](Self::ask_whether_endpoint_serves)
    /// refuses every later question — the arrival and the provider restore
    /// included. A question still marked in flight *here* has outlived its own
    /// transport timeout, since [`ENDPOINT_RECHECK`] is the longer of the two
    /// (held that way by the assertion beside it), so there is nothing left to
    /// protect. An answer that lands late is about this same endpoint and this
    /// same epoch, so applying it is still right.
    pub fn recheck_unanswered_chat_endpoint(&mut self) {
        if self.chat_probe == ChatProbe::Alive {
            return;
        }
        self.chat_probing = false;
        self.ask_whether_endpoint_serves();
    }

    /// Record whether the chat endpoint answered.
    ///
    /// `epoch` and `base_url` together say what the answer is *about*, and a
    /// reply that outlived either is dropped. The request is made off the
    /// reducer against a cloned config, so anything that happens inside its
    /// timeout would otherwise land the old verdict on the new situation.
    ///
    /// `base_url` catches a *replaced endpoint*. It cannot catch a `/provider`
    /// switch, which deliberately leaves `chat_llm` pointing at the local URL
    /// it stopped using, so the stale reply would match on URL and push
    /// "Detecting a local engine…" into whatever chat is now active, including
    /// a cloud one. `epoch` catches that: every
    /// [`forget_chat_probe`](Self::forget_chat_probe) — and so every provider
    /// switch, failed switch revert, and endpoint change — advances it, and an
    /// answer stamped with an earlier one is about a question nobody is still
    /// asking.
    ///
    /// An endpoint found silent *for the first time* also starts a local-engine
    /// detect, so the tab offers a way back rather than only reporting the dead
    /// end. Three things suppress that search, and none of them suppresses the
    /// verdict itself:
    ///
    /// - It was already `Down`. The endpoint is asked repeatedly while silent,
    ///   and searching on each answer would append the same offer to the
    ///   transcript over and over. A recovery still comes through, so the next
    ///   failure is a fresh transition and does search.
    /// - The registry has its own account of the port — anything other than
    ///   `Serving`, which is `Starting`, `Failed` or `Stopped`. A model that is
    ///   merely still loading does not answer yet, by design, and announcing a
    ///   hunt for a replacement is wrong; a managed instance the registry
    ///   already calls stopped or failed needs no hunt either, because the
    ///   dashboard knows what happened to it and
    ///   [`chat_endpoint_health`](Self::chat_endpoint_health) already says so.
    /// - The endpoint carries a credential. Detection only ever finds
    ///   unauthenticated local engines, so offering one in place of a gateway
    ///   the user configured deliberately is a downgrade they did not ask for.
    pub fn set_chat_probe_result(&mut self, base_url: &str, epoch: u64, alive: bool) {
        if epoch != self.chat_probe_epoch
            || self
                .chat_llm
                .as_ref()
                .is_none_or(|c| c.base_url != base_url)
        {
            return;
        }
        self.chat_probing = false;
        let was_down = self.chat_probe == ChatProbe::Down;
        self.chat_probe = if alive {
            ChatProbe::Alive
        } else {
            ChatProbe::Down
        };
        if alive || was_down || self.registered_endpoint_health() != ChatEndpointHealth::Serving {
            return;
        }
        let credentialled = self
            .chat_llm
            .as_ref()
            .is_some_and(|c| c.api_key.is_some() || c.auth_header.is_some());
        if !credentialled {
            self.request_detect();
        }
    }

    /// Discard the liveness verdict, because it was about a different endpoint.
    ///
    /// Called wherever `chat_llm` or the provider changes. A `Down` carried
    /// over would report a freshly accepted endpoint stopped before it has been
    /// asked anything.
    ///
    /// And from one place where neither changed:
    /// [`refresh_chat_endpoint_health`](Self::refresh_chat_endpoint_health),
    /// when the registry changes its opinion of the chat port while the verdict
    /// is `Down`. The endpoint is the same one; what is stale is the answer,
    /// which the registry has just contradicted. That call re-asks immediately
    /// afterwards — see there for why dropping the verdict first is what makes
    /// the re-ask meaningful.
    ///
    /// Clears the in-flight flag and the undrained dispatch edge too. An answer
    /// still on its way, or a question not yet sent, is about the endpoint
    /// being replaced; advancing the epoch is what makes
    /// `set_chat_probe_result` drop that answer on arrival, and leaving the
    /// in-flight flag set would block the new endpoint from being asked until
    /// the dead reply landed.
    pub(crate) const fn forget_chat_probe(&mut self) {
        self.chat_probe = ChatProbe::Unknown;
        self.chat_probing = false;
        self.chat_probe_dispatch = false;
        self.chat_probe_epoch = self.chat_probe_epoch.wrapping_add(1);
    }

    /// Record that the chat endpoint's port is served by a managed instance, so
    /// a later disappearance reads as "stopped" rather than "never watched".
    ///
    /// Called wherever `instances` changes. Latches on rather than tracking the
    /// instance both ways: the absence this exists to interpret is exactly the
    /// state that would otherwise clear it.
    ///
    /// The registry *changing its mind* about that port is also the registry
    /// contradicting a silent verdict, so the verdict is dropped and the
    /// endpoint asked again. Without this a restarted service stays reported
    /// stopped: the registry says serving, the stale answer says silent, and
    /// the stale answer wins.
    ///
    /// A change, not mere presence, which is why the registry's whole opinion
    /// is tracked in `chat_endpoint_registered` rather than read off the
    /// permanently-latching `chat_endpoint_managed`. This runs on every daemon
    /// snapshot, a couple of seconds apart, so re-asking merely because an
    /// instance is *still* there would ask a registered-but-hung endpoint far
    /// faster than [`ENDPOINT_RECHECK`] allows — and, because the re-ask drops
    /// the verdict before asking, every repeat failure would reach
    /// [`set_chat_probe_result`](Self::set_chat_probe_result) looking like the
    /// first one and set the local-engine search off again.
    ///
    /// Tracking the opinion rather than bare presence is what makes
    /// `Starting → Ready` a contradiction too. An instance that appears while
    /// still loading is an arrival, so it is asked — and it cannot answer yet,
    /// which writes `Down`. With only the absent→present edge watched, the
    /// instance then reaching `Ready` moved nothing, and
    /// [`chat_endpoint_health`](Self::chat_endpoint_health) read that stale
    /// `Down` against the registry's new `Serving` and reported a ready model
    /// stopped until the recheck cadence happened to come round.
    pub(crate) fn refresh_chat_endpoint_health(&mut self) {
        let observed = self.instance_health_on_chat_port();
        let changed = observed != self.chat_endpoint_registered;
        self.chat_endpoint_registered = observed;
        if observed.is_none() {
            return;
        }
        self.chat_endpoint_managed = true;
        if changed && self.chat_probe == ChatProbe::Down {
            self.forget_chat_probe();
            self.ask_whether_endpoint_serves();
        }
    }

    /// Accept the detected endpoint and enable chat. No-op when no endpoint is
    /// available. Focuses the input so the user can type immediately.
    ///
    /// Asks the endpoint whether it serves, because on this path nothing else
    /// ever will. Each of the three things that normally ask is already spent
    /// or unreachable by the time `y` is pressed:
    ///
    /// - **The tab arrival.** The dashboard opens on a tab, so
    ///   [`enter_tab`](AppState::enter_tab) ran once at startup — before
    ///   consent, which is exactly what
    ///   [`ask_whether_endpoint_serves`](Self::ask_whether_endpoint_serves)
    ///   gates on, so it was a no-op. Nothing re-enters a tab the user is
    ///   already sitting on, and accepting is a Chat-tab gesture.
    /// - **The registry edge.**
    ///   [`refresh_chat_endpoint_health`](Self::refresh_chat_endpoint_health)
    ///   returns before its re-ask whenever no instance holds the chat port —
    ///   permanently true for an endpoint the registry never tracked, which is
    ///   the kind this whole feature exists for.
    /// - **The recheck cadence.**
    ///   [`recheck_unanswered_chat_endpoint`](Self::recheck_unanswered_chat_endpoint)
    ///   does reach an unasked verdict, but no sooner than one
    ///   [`ENDPOINT_RECHECK`] after consent — and the first message is
    ///   typically sent inside that window, which is the dispatch this gate
    ///   exists to catch.
    ///
    /// Left unasked the verdict stays `Unknown`,
    /// [`chat_endpoint_health`](Self::chat_endpoint_health) falls through to a
    /// registry that answers `Serving` for anything it never tracked, and the
    /// first message is dispatched into the raw transport error the liveness
    /// check exists to replace.
    ///
    /// Narrowly, though — **only** when no managed instance holds the chat
    /// port. That is the whole of the gap: an endpoint the registry can
    /// account for is one the registry edge already watches, so asking early
    /// buys nothing there, while an early question has two ways to go wrong.
    ///
    /// A detect may be in flight or an offer waiting, in which case `chat_llm`
    /// is still the pre-discovery address: the question goes where the model
    /// is not, comes back silent, and sets a local-engine search off that the
    /// user watches fail. Both flows ask for themselves once the endpoint is
    /// settled — see [`accept_detect_offer`](Self::accept_detect_offer).
    ///
    /// And the answer lands a long way before the tab arrival that would
    /// otherwise have asked, so a model still coming up is heard as silent
    /// that much sooner. For an unregistered endpoint that changes nothing —
    /// it is reported silent either way, there being no second opinion — but
    /// for a registered one it would contradict a `Starting` the registry can
    /// already explain. A registry-tracked model accepted at this gate must
    /// behave exactly as it did before this question was ever asked here;
    /// `accepting_a_registry_tracked_endpoint_leaves_the_asking_to_the_registry`
    /// pins that no question goes out in that case.
    pub fn accept_chat_consent(&mut self) {
        if self.chat_llm.is_some() {
            self.chat_consent = ChatConsent::Accepted;
            self.chat_focused = true;
            if self.instance_health_on_chat_port().is_none()
                && !self.chat_detecting
                && self.chat_detect_offer.is_none()
            {
                self.ask_whether_endpoint_serves();
            }
        }
    }

    /// Decline the detected endpoint. Chat stays off (re-enable with `y`).
    ///
    /// Discards the liveness verdict on the way out, like every other site that
    /// leaves `chat_llm` pointing somewhere the question was not asked about.
    /// Not reachable with a verdict standing today — the only in-app path here
    /// needs `chat_consent` to be `Pending`/`Declined`, and
    /// [`ask_whether_endpoint_serves`](Self::ask_whether_endpoint_serves) will
    /// not ask unless it is `Accepted`, so there is nothing to forget. It is
    /// here so a future caller that reaches this from an accepted chat does not
    /// reintroduce the gap silently: the invariant is that declining leaves no
    /// verdict behind, not that nobody can currently arrive with one.
    pub const fn decline_chat_consent(&mut self) {
        if self.chat_llm.is_some() {
            self.chat_consent = ChatConsent::Declined;
            self.chat_focused = false;
            self.forget_chat_probe();
        }
    }

    /// Request an in-TUI local-engine probe. Raises the one-shot
    /// `chat_detect_dispatch` edge so `event_loop` runs the probe + `/v1/models`
    /// query off the reducer. No-op while a probe is already in flight or an
    /// offer is awaiting a decision. I/O-free.
    ///
    /// Reachable both from the pre-accept gate (`'d'` key) and, once
    /// `ChatConsent::Accepted`, from the `/detect` slash command (a focused
    /// `'d'` keypress is ordinary chat text at that point, so the gate key
    /// doesn't apply there — see `handle_slash_command`). When already
    /// accepted, echo the in-flight probe into the transcript since the
    /// pre-accept "detecting…" banner isn't drawn once chat is live.
    pub fn request_detect(&mut self) {
        if self.chat_detecting || self.chat_detect_offer.is_some() {
            return;
        }
        self.chat_detecting = true;
        self.chat_detect_msg = None;
        self.chat_detect_dispatch = true;
        if self.chat_consent == ChatConsent::Accepted {
            self.chat.push(ChatTurn::agent(
                "Detecting a local engine (Lemonade :13305 / vLLM :8000 / a rocm serve service)…"
                    .to_string(),
            ));
        }
    }

    /// Record the result of a detect attempt: `Some(cfg)` raises the offer
    /// prompt; `None` records a "nothing found" message. Clears the in-flight
    /// flag either way.
    ///
    /// Once `ChatConsent::Accepted`, the offer prompt is not drawn (the gate UI
    /// only renders pre-accept), so the result is also echoed into the
    /// transcript with the `/detect accept|save|dismiss` sub-commands needed to
    /// act on it.
    pub fn set_detect_result(&mut self, offer: Option<crate::llm::LlmConfig>) {
        self.chat_detecting = false;
        let accepted = self.chat_consent == ChatConsent::Accepted;
        if let Some(cfg) = offer {
            self.chat_detect_msg = None;
            if accepted {
                self.chat.push(ChatTurn::agent(format!(
                    "Detected a local engine: {}  (model: {}). Type `/detect accept` to \
                     switch now, `/detect save` to also persist it, or `/detect dismiss` \
                     to ignore.",
                    cfg.base_url, cfg.model
                )));
            }
            self.chat_detect_offer = Some(cfg);
        } else {
            self.chat_detect_offer = None;
            let msg = "no local engine found (Lemonade :13305 / vLLM :8000 / a rocm serve service)";
            if accepted {
                self.chat.push(ChatTurn::agent(msg.to_string()));
            } else {
                self.chat_detect_msg = Some(msg.to_string());
            }
        }
    }

    /// Accept the detected local endpoint for this session.
    ///
    /// Switches `chat_llm` to the offer and enables chat. The accepted endpoint
    /// is local, so this also selects the Local provider and raises the
    /// `chat_endpoint_rebuild` edge, marking the live agent for rebuild in
    /// `event_loop`. No-op when no offer is pending.
    ///
    /// Asks the accepted endpoint whether it serves, for the same reason
    /// [`on_local_provider_restored`](Self::on_local_provider_restored) does:
    /// the switch discards the verdict it was carrying, nothing else asks while
    /// the user stays on the Chat tab (they are already there — accepting is a
    /// Chat-tab gesture — so
    /// [`on_chat_tab_entered`](Self::on_chat_tab_entered) waits on an arrival
    /// they have no reason to make, and
    /// [`recheck_unanswered_chat_endpoint`](Self::recheck_unanswered_chat_endpoint)
    /// is a cadence rather than an answer, no sooner than one
    /// [`ENDPOINT_RECHECK`] away), and
    /// [`chat_endpoint_health`](Self::chat_endpoint_health) falls through to a
    /// registry that answers `Serving` for any endpoint it never tracked — true
    /// by construction for a detected engine, since the detect search exists to
    /// find the ones the registry cannot see. Left unasked, this flow reports
    /// the tab usable on nothing but optimism for the rest of the session: the
    /// headline case of the whole feature, entered the most direct way.
    ///
    /// This is the settled end of the case
    /// [`accept_chat_consent`](Self::accept_chat_consent) steps around: the
    /// endpoint here *is* the offer, discovered by a request that succeeded,
    /// where consent given mid-detect would be asking about the pre-discovery
    /// address. Which is why that one holds off while a detect is in flight
    /// and this one asks.
    ///
    /// The rebuild drain needs nothing further on its success arm: `event_loop`
    /// drains `chat_endpoint_rebuild` before `chat_probe_dispatch`, so the edge
    /// raised here is still standing when the probe is sent, and a *failed*
    /// rebuild reverts through `forget_chat_probe` + `on_local_provider_restored`,
    /// which is the arm that has to re-ask.
    pub fn accept_detect_offer(&mut self) {
        if let Some(cfg) = self.chat_detect_offer.take() {
            // Capture what the optimistic switch is about to replace, *before*
            // replacing any of it, so the drain can put it all back if the
            // rebuild fails. The endpoint belongs in that snapshot as much as
            // the provider does: a failed build leaves the live `agent` on the
            // endpoint it was built from, and `chat_llm` is what the liveness
            // question and the registry port correlation are both read off.
            let replaced = ChatEndpointRebuild {
                provider: self.active_provider,
                llm: self.chat_llm.clone(),
                endpoint_managed: self.chat_endpoint_managed,
                endpoint_registered: self.chat_endpoint_registered,
            };
            self.chat_llm = Some(cfg);
            self.chat_consent = ChatConsent::Accepted;
            self.chat_focused = true;
            // A new endpoint has its own liveness history; carrying the old
            // latch over would report the new one stopped before it is seen.
            // The registry's last opinion is cleared with it for the same
            // reason it is captured above: it was about the old port.
            self.chat_endpoint_managed = false;
            self.chat_endpoint_registered = None;
            self.forget_chat_probe();
            // The accepted endpoint is local; align the displayed provider and
            // raise the rebuild edge so `event_loop` swaps the live agent to it
            // (the startup agent may be a cloud gateway — see
            // `chat_endpoint_rebuild`).
            self.active_provider = ChatProvider::Local;
            self.chat_endpoint_rebuild = Some(replaced);
            // After the provider is aligned, not before: the gate below checks
            // it.
            self.ask_whether_endpoint_serves();
        }
    }

    /// Refuse a dispatch the endpoint is known not to answer, and say so.
    ///
    /// Returns `true` when the caller must stop, having pushed
    /// [`ENDPOINT_DOWN_MSG`] as an error turn: what happened, and the way back.
    /// `false` leaves the transcript untouched and the caller carries on.
    ///
    /// One helper rather than the same three lines at each site, because the
    /// drain behind `chat_dispatch` has no liveness check of its own — it
    /// attempts the request and surfaces whatever transport error comes back,
    /// which is the thing this feature exists to replace. So the guard belongs
    /// to **every** site that raises that edge, and there are three:
    /// [`submit_chat`](Self::submit_chat), the `/chat <prompt>` passthrough in
    /// `handle_slash_command`, and
    /// [`on_approval_result`](Self::on_approval_result). The last of those went
    /// unguarded until it was pointed out; a shared helper is what stops a
    /// fourth site reintroducing the gap by simply not knowing about it.
    pub(crate) fn refuse_dispatch_if_endpoint_down(&mut self) -> bool {
        if self.chat_endpoint_health().blocks_send() {
            self.chat
                .push(ChatTurn::error(ENDPOINT_DOWN_MSG.to_string()));
            return true;
        }
        false
    }

    /// Dismiss the detected-endpoint offer, leaving the prior chat config and
    /// consent untouched.
    pub fn dismiss_detect_offer(&mut self) {
        self.chat_detect_offer = None;
    }

    /// Accept the detected endpoint **and** persist it.
    ///
    /// Same as [`accept_detect_offer`](Self::accept_detect_offer) (which selects
    /// the Local provider and raises the endpoint-rebuild edge), then raise the
    /// one-shot `chat_persist_dispatch` edge so `event_loop` writes
    /// `tui.chat_url`/`tui.chat_model` to the config file. No-op when no offer
    /// is pending.
    pub fn save_detect_offer(&mut self) {
        let had_offer = self.chat_detect_offer.is_some();
        self.accept_detect_offer();
        if had_offer {
            self.chat_persist_dispatch = true;
        }
    }

    /// Submit the current chat input. Empty / whitespace-only input is
    /// ignored. Pushes the user turn, marks the request in-flight, and raises
    /// the one-shot `chat_dispatch` edge so `event_loop` spawns the agent
    /// round-trip. Stays I/O-free (the spawn happens outside the reducer).
    pub fn submit_chat(&mut self) {
        // Ignore submits while a request is in flight — prevents a double-Enter
        // from spawning two racing agent tasks with desynced history.
        if self.chat_sending {
            return;
        }
        let text = self.chat_input.trim().to_string();
        if text.is_empty() {
            return;
        }
        // Slash commands are handled locally (nav/overlays/read-only tools) and
        // never reach the LLM. A `/`-prefixed line is ALWAYS consumed here, even
        // when unknown (it gets an error turn) — only non-slash text is sent on.
        if self.handle_slash_command(&text) == SlashOutcome::Handled {
            self.chat_input.clear();
            return;
        }
        // Refuse a message the endpoint is known not to answer. Deliberately
        // below the slash branch — `/detect` and `/provider` are the ways out,
        // so they must still run.
        if self.refuse_dispatch_if_endpoint_down() {
            self.chat_input.clear();
            return;
        }
        self.chat.push(ChatTurn::user(text));
        self.chat_input.clear();
        self.chat_sending = true;
        self.chat_dispatch = true;
    }

    /// Capture a read-only telemetry snapshot for the chat tools. Plain owned
    /// clones — tools read this without touching the reducer or `&AppState`.
    pub fn state_snapshot(&self) -> crate::agent::StateSnapshot {
        crate::agent::StateSnapshot {
            latest: self.latest.clone(),
            instances: self.instances.values().cloned().collect(),
            bench_rows: self.bench_rows.iter().cloned().collect(),
        }
    }

    /// The transcript turn the in-flight reply is being streamed into, when
    /// there is one.
    ///
    /// The ONE answer to "is that turn mine", asked by every handler that
    /// touches a streamed turn ([`on_chat_delta`](Self::on_chat_delta),
    /// [`on_chat_reply`](Self::on_chat_reply),
    /// [`on_chat_error`](Self::on_chat_error) and
    /// [`chat_streaming`](Self::chat_streaming)). Held here rather than
    /// re-spelled at each site: the delta and reply spellings were identical
    /// by hand and either could have been tightened alone.
    ///
    /// Re-checks the role rather than trusting the index, so an index that
    /// outlived its turn — or that names a slot something else has taken —
    /// reads as "no turn of mine", which the callers all handle: the next
    /// delta opens a fresh one and the reply appends its own. That is the exit
    /// the orphaned-fragment case needs — no path can leave text in a turn
    /// nothing will ever finish. Emptying the transcript has the same shape,
    /// though `/clear` cannot itself run under a stream: slash lines go
    /// through `submit_chat`, which refuses while `chat_sending` is set.
    fn streamed_turn(&self) -> Option<usize> {
        let idx = self.chat_stream_turn?;
        self.chat
            .get(idx)
            .filter(|t| t.role == ChatRole::Agent)
            .map(|_| idx)
    }

    /// Whether the in-flight reply has begun arriving, i.e. the transcript is
    /// already showing the answer.
    ///
    /// The distinction `chat_sending` alone cannot make: "asked, nothing back
    /// yet" (show the waiting indicator) versus "the answer is coming in"
    /// (the transcript is the progress indicator).
    pub fn chat_streaming(&self) -> bool {
        self.streamed_turn().is_some()
    }

    /// Handle a piece of the in-flight reply: start, or extend, the `Agent`
    /// turn the answer is being written into. Called from `event_loop` on
    /// `ClientMsg::ChatDelta`.
    ///
    /// The turn is created on the FIRST delta rather than at submit time, so
    /// a backend that never streams, and a request that fails before saying
    /// anything, leave no empty turn behind to clean up. Every dispatch site
    /// (`submit_chat`, the `/retry`-style slash paths, the post-approval
    /// follow-up) therefore streams without having to push a placeholder of
    /// its own.
    ///
    /// Later pieces extend the turn this stream opened, by index — NOT whatever
    /// turn happens to be last. A `/model` summary, a `/plan` review or a
    /// `/detect` result landing between two deltas is appended below the
    /// answer and left alone, and the rest of the answer still goes where the
    /// first piece went.
    pub fn on_chat_delta(&mut self, text: String) {
        // Nothing in flight means this is a leftover from a request that has
        // already ended; it must not invent a turn.
        if !self.chat_sending || text.is_empty() {
            return;
        }
        if let Some(idx) = self.streamed_turn() {
            self.chat[idx].content.push_str(&text);
        } else {
            self.chat.push(ChatTurn::agent(text));
            self.chat_stream_turn = Some(self.chat.len() - 1);
        }
    }

    /// Handle a successful agent reply: append an `Agent` turn, clear the
    /// in-flight flag. Called from `event_loop` on `ClientMsg::ChatReply`.
    ///
    /// When the reply was streamed this FINALISES the turn the deltas were
    /// written into rather than appending a second one: `text` is the whole
    /// reply, annotated with the tools that fired, so it replaces the
    /// accumulated text instead of doubling it. The turn is found by index
    /// ([`streamed_turn`](Self::streamed_turn)), so an unrelated Agent turn
    /// pushed while the answer was arriving is never the one overwritten.
    pub fn on_chat_reply(&mut self, text: String) {
        match self.streamed_turn() {
            Some(idx) => self.chat[idx].content = text,
            None => self.chat.push(ChatTurn::agent(text)),
        }
        self.chat_stream_turn = None;
        self.chat_sending = false;
    }

    /// Handle an agent failure: append an `Error` turn, clear the in-flight
    /// flag. Called on `ClientMsg::ChatError` — never panics.
    ///
    /// A stream that failed part-way has already written a partial `Agent`
    /// turn. That text is what the model really said, so it stays and the
    /// error is appended after it; only a blank one is dropped, so the error
    /// is not preceded by an empty reply. Blank rather than empty because a
    /// backend whose first piece was whitespace has still said nothing.
    ///
    /// Removes it by index — `chat_stream_turn` is the only index this reducer
    /// keeps, and it is cleared on the next line, so nothing is left pointing
    /// past the shift.
    pub fn on_chat_error(&mut self, message: String) {
        if let Some(idx) = self.streamed_turn()
            && self.chat[idx].content.trim().is_empty()
        {
            self.chat.remove(idx);
        }
        self.chat_stream_turn = None;
        self.chat.push(ChatTurn::error(message));
        self.chat_sending = false;
    }
}

#[cfg(test)]
mod tests {
    use rocm_dash_core::metrics::{Instance, InstanceStatus};
    use rocm_dash_core::protocol::Event;

    use super::ENDPOINT_DOWN_MSG;
    use crate::app::test_support::st;
    use crate::app::types::NO_CHAT_BACKEND_MSG;
    use crate::app::{
        AppState, ChatConsent, ChatEndpointHealth, ChatProbe, ChatProvider, ChatRole, ChatTurn,
    };

    const SERVED_PORT: u16 = 8000;

    /// A chat accepted against a model served on `SERVED_PORT`, with the
    /// dashboard already having seen the instance serving it.
    ///
    /// Drives the real event path (`apply_event`) rather than writing
    /// `instances` directly — the wiring between an instance arriving and the
    /// chat endpoint noticing is exactly what is under test.
    fn chatting_with_a_served_model() -> AppState {
        chatting_with_a_served_model_at("127.0.0.1")
    }

    /// As [`chatting_with_a_served_model`], but with the loopback address
    /// spelled however the user configured it.
    fn chatting_with_a_served_model_at(host: &str) -> AppState {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://{host}:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.apply_event(Event::InstanceDiscovered(served_instance()));
        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Serving,
            "precondition: the model is being served"
        );
        s
    }

    fn served_instance() -> Instance {
        Instance {
            container_id: "svc".into(),
            port: Some(SERVED_PORT),
            status: InstanceStatus::Ready,
            ..Default::default()
        }
    }

    /// Stopping a service removes its record, so the dashboard sees the
    /// instance vanish rather than turn `Stopped`.
    fn stop_serving(s: &mut AppState) {
        s.apply_event(Event::InstanceGone {
            container_id: "svc".into(),
        });
    }

    /// Scenario 1 — the chat tab reflects that the model is gone, and the
    /// earlier conversation survives.
    #[test]
    fn stopping_the_served_model_marks_the_chat_endpoint_down() {
        let mut s = chatting_with_a_served_model();
        s.chat.push(ChatTurn::user("earlier question"));
        s.chat.push(ChatTurn::agent("earlier answer"));

        stop_serving(&mut s);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Stopped);
        assert!(
            s.chat_endpoint_health().blocks_send(),
            "a stopped endpoint must not accept a message"
        );
        assert_eq!(s.chat.len(), 2, "the transcript is kept, not discarded");
    }

    /// The registry has to keep watching an endpoint whose loopback address is
    /// spelled in one of the `inet_aton` shorthands a resolver expands.
    ///
    /// `chat_endpoint_port` gating on the probe's strict `is_loopback_host`
    /// made this `None`, and `registered_endpoint_health` answers `Serving`
    /// unconditionally for `None` — while `is_local_http_endpoint`'s equally
    /// strict parse kept the HTTP probe off it too. Both liveness mechanisms
    /// were then silent and the tab stayed usable over a stopped model.
    ///
    /// The host and the expected verdict are both literals: deriving either
    /// from the gate under test would pass whatever the gate did.
    #[test]
    fn a_shorthand_loopback_spelling_is_still_watched_by_the_registry() {
        let mut s = chatting_with_a_served_model_at("127.1");

        stop_serving(&mut s);

        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Stopped,
            "`http://127.1:8000/v1` is the loopback endpoint the registry just \
             lost, so it must read as stopped"
        );
    }

    /// Scenario 2 — sending to a stopped model explains the problem instead of
    /// dispatching a request that can only come back as a transport error.
    #[test]
    fn sending_to_a_stopped_model_explains_instead_of_dispatching() {
        let mut s = chatting_with_a_served_model();
        stop_serving(&mut s);

        s.chat_input = "are you there?".into();
        s.submit_chat();

        assert!(
            !s.chat_dispatch,
            "no request may be dispatched to a stopped endpoint"
        );
        assert!(!s.chat_sending, "and nothing may be left spinning");
        let last = s.chat.last().expect("a turn explaining the refusal");
        assert_eq!(last.role, ChatRole::Error);
        assert_eq!(last.content, ENDPOINT_DOWN_MSG);
        assert!(
            last.content.contains("/detect"),
            "the refusal must name a way back, got: {}",
            last.content
        );
    }

    /// Scenario 3 — the recovery commands are the way out of the stopped
    /// state, so they must still run while it holds.
    #[test]
    fn slash_commands_still_run_while_the_model_is_stopped() {
        let mut s = chatting_with_a_served_model();
        stop_serving(&mut s);

        s.chat_input = "/detect".into();
        s.submit_chat();

        assert!(
            s.chat_detect_dispatch,
            "/detect must still reach the detect flow when the endpoint is down"
        );
        assert!(
            s.chat.iter().all(|t| t.content != ENDPOINT_DOWN_MSG),
            "a slash command must not be refused as an unanswerable message"
        );
    }

    /// Scenario 4 — serving the model again restores chat without the user
    /// reconfiguring anything. A restarted service gets a fresh id, so this
    /// also pins that recovery is matched by port rather than by instance id.
    #[test]
    fn serving_the_model_again_restores_chat() {
        let mut s = chatting_with_a_served_model();
        stop_serving(&mut s);
        assert!(s.chat_endpoint_health().blocks_send());

        s.apply_event(Event::InstanceDiscovered(Instance {
            container_id: "svc-restarted".into(),
            ..served_instance()
        }));

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
        s.chat_input = "back?".into();
        s.submit_chat();
        assert!(s.chat_dispatch, "chat accepts messages again");
    }

    /// Scenario 5 — a cloud provider is reached through its own backend, and
    /// `chat_llm` still holds the local URL it replaced. A locally served model
    /// stopping must not block a chat that never touched it.
    #[test]
    fn a_stopped_local_model_does_not_block_a_remote_provider() {
        let mut s = chatting_with_a_served_model();
        s.active_provider = ChatProvider::Anthropic;

        stop_serving(&mut s);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
        s.chat_input = "still fine".into();
        s.submit_chat();
        assert!(
            s.chat_dispatch,
            "the remote provider still accepts messages"
        );
    }

    /// A local engine the dashboard never saw registered (started by hand,
    /// found by `/detect`) has no instance to watch. Its absence from the map
    /// is the normal state, and must never be read as "stopped".
    #[test]
    fn an_engine_that_was_never_registered_is_not_reported_stopped() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
        s.chat_input = "hello".into();
        s.submit_chat();
        assert!(s.chat_dispatch);
    }

    /// Pointing the chat at a different endpoint starts its liveness history
    /// over. Carrying the old one across would report a perfectly good new
    /// endpoint stopped before anything had been seen on it.
    #[test]
    fn switching_endpoints_does_not_inherit_the_old_ones_liveness() {
        let mut s = chatting_with_a_served_model();
        stop_serving(&mut s);
        assert!(s.chat_endpoint_health().blocks_send());

        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{}/v1", SERVED_PORT + 7),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
    }

    /// An instance on a different port is not this chat's endpoint, so its
    /// coming and going says nothing about whether the model is served.
    #[test]
    fn an_instance_on_another_port_is_not_this_chat_endpoint() {
        let mut s = chatting_with_a_served_model();
        s.apply_event(Event::InstanceDiscovered(Instance {
            container_id: "other".into(),
            port: Some(SERVED_PORT + 1),
            status: InstanceStatus::Ready,
            ..Default::default()
        }));
        stop_serving(&mut s);

        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Stopped,
            "an unrelated instance must not stand in for the stopped one"
        );
    }

    /// Deliver a liveness answer about whichever endpoint the chat is using,
    /// which is what the event loop does for an answer that is not stale.
    fn answer_probe(s: &mut AppState, alive: bool) {
        let url = s
            .chat_llm
            .as_ref()
            .expect("an endpoint to answer about")
            .base_url
            .clone();
        let epoch = s.chat_probe_epoch;
        s.set_chat_probe_result(&url, epoch, alive);
    }

    /// Answer the question the reducer actually raised, the way `event_loop`
    /// does: it sends a request only while `chat_probe_dispatch` is standing,
    /// so no verdict can be recorded for a question nobody asked.
    ///
    /// [`answer_probe`] writes the verdict unconditionally, which is right for
    /// a test whose subject is what the verdict then does. It is wrong for one
    /// whose subject is that the question gets raised at all: such a test
    /// passes with the thing that raises it deleted, because the verdict was
    /// handed to it rather than earned.
    fn answer_the_question_asked(s: &mut AppState, alive: bool) {
        assert!(
            std::mem::take(&mut s.chat_probe_dispatch),
            "no liveness question was raised, so `event_loop` would send nothing \
             and there is no answer to record"
        );
        answer_probe(s, alive);
    }

    /// A chat accepted against an endpoint the dashboard never registered —
    /// restored from config, or an engine started outside the CLI. The registry
    /// has nothing to say about it, so only asking it can tell.
    fn chatting_with_an_unregistered_endpoint() -> AppState {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Serving,
            "precondition: the registry reports nothing either way"
        );
        s
    }

    /// The defect: an endpoint no instance registry can see stops answering,
    /// and until it is asked the tab presents a chat surface that cannot work.
    #[test]
    fn an_unregistered_endpoint_that_stops_answering_is_reported_stopped() {
        let mut s = chatting_with_an_unregistered_endpoint();

        answer_probe(&mut s, false);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Stopped);
        assert!(
            s.chat_endpoint_health().blocks_send(),
            "the tab must refuse a message it knows cannot be answered"
        );
    }

    /// And the message is refused with the explanation, not dispatched into a
    /// transport error.
    #[test]
    fn a_silent_endpoint_refuses_the_message_instead_of_dispatching() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);

        s.chat_input = "are you there?".into();
        s.submit_chat();

        assert!(!s.chat_dispatch, "no request may reach a silent endpoint");
        let last = s.chat.last().expect("a turn explaining the refusal");
        assert_eq!(last.role, ChatRole::Error);
        assert_eq!(last.content, ENDPOINT_DOWN_MSG);
    }

    /// `/chat <prompt>` is a passthrough that dispatches from inside the slash
    /// branch, which `submit_chat`'s refusal sits *below* — so it has to carry
    /// the same guard itself or it is a way around the whole feature. Driven
    /// through `submit_chat` rather than `handle_slash_command` so it pins the
    /// route a user actually types, including the ordering that caused the gap.
    #[test]
    fn a_silent_endpoint_refuses_a_slash_chat_passthrough_too() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);

        s.chat_input = "/chat are you there?".into();
        s.submit_chat();

        assert!(
            !s.chat_dispatch,
            "/chat must not smuggle a message past the refusal"
        );
        assert!(
            !s.chat_sending,
            "and must not leave the chat wedged in-flight waiting for a reply \
             that was never requested"
        );
        let last = s.chat.last().expect("a turn explaining the refusal");
        assert_eq!(last.role, ChatRole::Error);
        assert_eq!(last.content, ENDPOINT_DOWN_MSG);
    }

    /// A guard against over-blocking rather than a pin on the guard itself: it
    /// passes with the refusal reverted, and is here so a future `/chat` arm
    /// that refused unconditionally could not go unnoticed. What it adds over
    /// `slash::tests::slash_chat_passthrough_submits_prompt`, which already
    /// covers the no-endpoint case, is the route through `submit_chat` with a
    /// probe that answered `Alive`.
    #[test]
    fn a_healthy_endpoint_still_dispatches_a_slash_chat_passthrough() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, true);

        s.chat_input = "/chat hello".into();
        s.submit_chat();

        assert!(
            s.chat_dispatch,
            "a live endpoint still takes the passthrough"
        );
        assert!(s.chat_sending);
        let last = s.chat.last().expect("the user turn");
        assert_eq!(last.role, ChatRole::User);
        assert_eq!(last.content, "hello");
    }

    /// An endpoint that answers must not be reported stopped, or the fix trades
    /// one wrong verdict for another.
    #[test]
    fn an_endpoint_that_answers_stays_ready_to_send() {
        let mut s = chatting_with_an_unregistered_endpoint();

        answer_probe(&mut s, true);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
        s.chat_input = "hello".into();
        s.submit_chat();
        assert!(s.chat_dispatch);
    }

    /// Asking for the model list cannot tell an endpoint still coming up from
    /// one that is gone, so it must not overrule the registry, which can.
    /// Downgrading `Starting` would turn a wait into an error.
    #[test]
    fn a_silent_endpoint_does_not_overrule_a_registry_that_says_starting() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.apply_event(Event::InstanceDiscovered(Instance {
            container_id: "svc".into(),
            port: Some(SERVED_PORT),
            status: InstanceStatus::Starting { phase: None },
            ..Default::default()
        }));

        answer_probe(&mut s, false);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Starting);
        assert!(
            !s.chat_endpoint_health().blocks_send(),
            "a model still starting is worth waiting on, not an error"
        );
        assert!(
            !s.chat_detect_dispatch,
            "a model that is merely still loading must not set off a hunt for a \
             replacement — not answering yet is what starting up looks like"
        );
        assert!(
            s.chat.is_empty(),
            "and nothing is announced in the transcript"
        );
    }

    /// The registry's `Failed` names a cause the liveness verdict cannot, so it
    /// must survive rather than be flattened to a generic "stopped".
    #[test]
    fn a_silent_endpoint_does_not_flatten_a_registry_failure() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.apply_event(Event::InstanceDiscovered(Instance {
            container_id: "svc".into(),
            port: Some(SERVED_PORT),
            status: InstanceStatus::Error,
            ..Default::default()
        }));

        answer_probe(&mut s, false);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Failed);
        assert!(
            !s.chat_detect_dispatch,
            "the registry already explains the silence; the remedy is the \
             service log, not a different engine"
        );
    }

    /// A replay seek wipes `instances`, so the registry's recorded opinion of
    /// the chat port has to go with them.
    ///
    /// Left behind, the instance arriving again as the replay repopulates is
    /// not a *change* of opinion, so nothing contradicts a silent verdict
    /// carried across the seek and the tab stays stuck reporting a running
    /// model stopped. `reset_for_seek` was the one mutator of that map not
    /// refreshing the tracking.
    #[test]
    fn a_replay_seek_lets_the_chat_endpoint_be_asked_again_when_the_instance_returns() {
        let mut s = chatting_with_a_served_model();
        answer_probe(&mut s, false);
        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Stopped,
            "precondition: the endpoint answered nothing"
        );

        s.reset_for_seek();
        s.apply_event(Event::InstanceDiscovered(served_instance()));

        assert!(
            s.chat_probe_dispatch,
            "the instance coming back after a seek is an arrival, so the \
             silent verdict must be re-asked rather than left to stand"
        );
    }

    /// The third registry state that suppresses the search, and the one the
    /// guard's own doc used to leave out: a managed instance the registry
    /// already calls `Stopped` when the Chat tab is opened on it.
    ///
    /// The dashboard knows what happened to that port and the tab already says
    /// so, so a silent answer about it confirms rather than reports — and a
    /// rule naming only `Starting` and `Failed` would hunt for a replacement
    /// engine here, which is the mutation this pins.
    #[test]
    fn a_registry_stopped_instance_is_not_a_reason_to_hunt_for_another_engine() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.apply_event(Event::InstanceDiscovered(Instance {
            container_id: "svc".into(),
            port: Some(SERVED_PORT),
            status: InstanceStatus::Stopped,
            ..Default::default()
        }));

        answer_probe(&mut s, false);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Stopped);
        assert!(
            !s.chat_detect_dispatch,
            "the registry already accounts for this silence; restarting the \
             instance is the remedy, not a different engine"
        );
    }

    /// A silent endpoint also looks for a live one, so the tab offers a way
    /// back rather than only reporting the dead end.
    #[test]
    fn a_silent_endpoint_starts_looking_for_a_live_one() {
        let mut s = chatting_with_an_unregistered_endpoint();

        answer_probe(&mut s, false);

        assert!(
            s.chat_detect_dispatch,
            "a dead endpoint must start a search for a working one"
        );
    }

    /// The endpoint is asked on every arrival at the tab, so a user moving
    /// between tabs must not collect a fresh offer in the transcript each time.
    #[test]
    fn an_endpoint_that_stays_silent_is_not_searched_over_and_over() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        let turns_after_first = s.chat.len();
        s.chat_detect_dispatch = false; // event_loop consumed the edge
        s.set_detect_result(None); // nothing found; clears chat_detecting

        answer_probe(&mut s, false);

        assert!(
            !s.chat_detect_dispatch,
            "an endpoint already known silent must not be searched again"
        );
        assert_eq!(
            s.chat.len(),
            turns_after_first + 1,
            "only the first search reports into the transcript"
        );
    }

    /// An endpoint that comes back and then stops again is a fresh failure, so
    /// the search runs for it.
    #[test]
    fn an_endpoint_that_recovers_and_stops_again_is_searched_again() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        s.chat_detect_dispatch = false;
        s.set_detect_result(None);
        answer_probe(&mut s, true);

        answer_probe(&mut s, false);

        assert!(s.chat_detect_dispatch);
    }

    /// Detection only ever finds unauthenticated local engines, so swapping one
    /// in for a gateway the user configured with a key is a downgrade they did
    /// not ask for. It is still reported stopped.
    #[test]
    fn a_credentialled_endpoint_is_reported_stopped_but_never_swapped() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: "https://gateway.example/v1".into(),
                model: "m".into(),
                model_named: true,
                api_key: Some("k".into()),
                auth_header: None,
            }),
            true,
        );

        answer_probe(&mut s, false);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Stopped);
        assert!(
            !s.chat_detect_dispatch,
            "a configured gateway must not be replaced by a local engine"
        );
    }

    /// Switching to a cloud backend leaves `chat_llm` pointing at the local URL
    /// it replaced, so a verdict taken against that URL must not be read once
    /// the chat no longer goes there. This covers the reading side;
    /// `opening_the_chat_tab_on_a_cloud_backend_asks_nothing` covers never
    /// taking one.
    #[test]
    fn a_silent_local_endpoint_does_not_stop_a_cloud_backend() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        assert!(s.chat_endpoint_health().blocks_send(), "precondition");

        s.active_provider = ChatProvider::Anthropic;

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
        s.chat_input = "still fine".into();
        s.submit_chat();
        assert!(s.chat_dispatch, "the cloud backend still accepts messages");
    }

    /// The refusal tells the user to start the model again, so starting it
    /// again has to work — without them leaving the tab, which is a gesture
    /// nothing mentions. The verdict is only ever written when the endpoint is
    /// asked, so recovery means asking again.
    #[test]
    fn a_restarted_endpoint_is_picked_up_without_leaving_the_tab() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        assert!(s.chat_endpoint_health().blocks_send(), "precondition");

        s.recheck_unanswered_chat_endpoint();
        assert!(s.chat_probe_dispatch, "a silent endpoint is asked again");
        s.chat_probe_dispatch = false;
        answer_probe(&mut s, true);

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
        s.chat_input = "back?".into();
        s.submit_chat();
        assert!(s.chat_dispatch, "chat accepts messages again");
    }

    /// An endpoint that is answering is never asked again, so the steady state
    /// of a healthy chat costs nothing.
    #[test]
    fn a_healthy_endpoint_is_not_asked_again() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, true);
        s.chat_probe_dispatch = false;

        s.recheck_unanswered_chat_endpoint();

        assert!(!s.chat_probe_dispatch);
    }

    /// A question that goes unanswered must not strand the tab.
    ///
    /// Everything but the cadence asks on an *edge*, and an edge raises a
    /// question rather than returning an answer — `forget_chat_probe` drops the
    /// verdict and whatever was in flight, then something else has to carry a
    /// new question all the way back. If that does not happen, the verdict sits
    /// at `Unknown`, which `chat_endpoint_health` reads through to a registry
    /// that calls any endpoint it never tracked `Serving`: the tab draws a
    /// usable chat over an endpoint it has just been told nothing about, and
    /// accepts a message into it.
    ///
    /// Gated on `Down` alone that state was terminal for as long as the user
    /// stayed on the tab — the one thing that re-asks was gated on the verdict
    /// that had just been dropped.
    #[test]
    fn an_endpoint_left_without_a_verdict_is_asked_again() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        assert!(s.chat_endpoint_health().blocks_send(), "precondition");

        // Exactly what a contradicted verdict leaves behind, through the
        // production path that leaves it: no verdict, nothing in flight, and
        // the dispatch edge cleared with them.
        s.forget_chat_probe();
        assert!(
            !s.chat_probe_dispatch,
            "precondition: no question is outstanding"
        );
        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Serving,
            "precondition: with no verdict the tab reads the dead endpoint as usable"
        );

        s.recheck_unanswered_chat_endpoint();

        assert!(
            s.chat_probe_dispatch,
            "an endpoint with no verdict must be asked again"
        );
    }

    /// The in-flight latch must not outlive the question it guards.
    ///
    /// `chat_probing` exists to stop a second question going out while one is
    /// still outstanding, and it is cleared by the answer. An answer that never
    /// arrives therefore leaves it set forever, and
    /// `ask_whether_endpoint_serves` refuses every later question on it — so
    /// the arrival, the provider restore and this cadence all become silent
    /// no-ops and the endpoint is never asked again.
    ///
    /// The cadence is where that is safe to break, and the reason is the
    /// constants: a question carries `MODELS_TIMEOUT` and the cadence is
    /// `ENDPOINT_RECHECK`, so one still marked in flight here has already
    /// outlived its own transport timeout. The assertion beside
    /// `ENDPOINT_RECHECK` holds the two in that order.
    #[test]
    fn a_question_that_outlived_its_timeout_does_not_block_the_next_one() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        assert!(s.chat_endpoint_health().blocks_send(), "precondition");

        // A question went out and nothing ever answered it.
        s.ask_whether_endpoint_serves();
        s.chat_probe_dispatch = false;
        assert!(s.chat_probing, "precondition: a question is outstanding");

        s.recheck_unanswered_chat_endpoint();

        assert!(
            s.chat_probe_dispatch,
            "a lost question must not block the next one"
        );
    }

    /// The registry seeing the instance return contradicts a silent verdict,
    /// and the registry is the better evidence. Without this a restarted
    /// managed service stayed blocked: registry says serving, stale answer says
    /// silent, stale answer wins.
    #[test]
    fn an_instance_returning_to_the_registry_clears_a_silent_verdict() {
        let mut s = chatting_with_a_served_model();
        stop_serving(&mut s);
        answer_probe(&mut s, false);
        assert!(s.chat_endpoint_health().blocks_send(), "precondition");

        s.apply_event(Event::InstanceDiscovered(Instance {
            container_id: "svc-restarted".into(),
            ..served_instance()
        }));

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
        assert!(s.chat_probe_dispatch, "and the endpoint is asked afresh");
    }

    /// The request is made off the reducer against a cloned endpoint, so an
    /// answer can arrive after the chat has been pointed somewhere else. It is
    /// about the endpoint that was replaced and says nothing about the new one.
    #[test]
    fn an_answer_about_a_replaced_endpoint_is_discarded() {
        let mut s = chatting_with_an_unregistered_endpoint();
        let asked = s.chat_llm.as_ref().expect("endpoint").base_url.clone();
        s.enter_tab(crate::app::ActiveTab::Chat);

        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{}/v1", SERVED_PORT + 7),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        // The *current* epoch, so the URL is the only thing that makes this
        // answer stale — the epoch guard is `an_answer_after_a_provider_switch
        // _is_discarded`'s subject, and sharing one here would let either guard
        // alone carry both tests.
        let epoch = s.chat_probe_epoch;
        s.set_chat_probe_result(&asked, epoch, false);

        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Serving,
            "the new endpoint has not been asked anything"
        );
    }

    /// The companion case the URL guard cannot catch. A `/provider` switch
    /// deliberately leaves `chat_llm` pointing at the local endpoint it stopped
    /// using, so a reply about that endpoint matches on URL — and applying it
    /// would push a local-engine hunt into a cloud chat that never touched it.
    /// A question raised but not yet drained is about the backend the switch
    /// leaves behind, so it has to go with the verdict. Left queued, the event
    /// loop would send it after the switch and stamp it with the *new* epoch,
    /// making a stale question look current.
    #[test]
    fn a_question_not_yet_sent_is_dropped_when_the_chat_moves_on() {
        let mut s = chatting_with_an_unregistered_endpoint();
        s.enter_tab(crate::app::ActiveTab::Chat);
        assert!(
            s.chat_probe_dispatch,
            "precondition: a question is queued but not yet sent"
        );

        s.active_provider = ChatProvider::Anthropic;
        s.forget_chat_probe();

        assert!(!s.chat_probe_dispatch);
    }

    #[test]
    fn an_answer_after_a_provider_switch_is_discarded() {
        let mut s = chatting_with_an_unregistered_endpoint();
        s.enter_tab(crate::app::ActiveTab::Chat);
        let asked = s.chat_llm.as_ref().expect("endpoint").base_url.clone();
        let epoch = s.chat_probe_epoch;

        // What `/provider anthropic` does to the reducer: the endpoint is left
        // alone, so only the epoch distinguishes before from after.
        s.active_provider = ChatProvider::Anthropic;
        s.forget_chat_probe();
        s.set_chat_probe_result(&asked, epoch, false);

        assert_eq!(
            s.chat_probe,
            ChatProbe::Unknown,
            "a verdict about the backend the chat left must not be recorded"
        );
        assert!(
            !s.chat_detect_dispatch && s.chat.is_empty(),
            "and no local-engine hunt may be announced in a cloud chat"
        );
    }

    /// And swapping the endpoint must not leave the question marked in flight,
    /// or the new endpoint is never asked at all.
    #[test]
    fn swapping_the_endpoint_lets_the_new_one_be_asked() {
        let mut s = chatting_with_an_unregistered_endpoint();
        s.enter_tab(crate::app::ActiveTab::Chat);
        s.chat_probe_dispatch = false;

        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{}/v1", SERVED_PORT + 7),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(s.chat_probe_dispatch);
    }

    /// Arriving at the Chat tab is what triggers the question.
    #[test]
    fn opening_the_chat_tab_asks_whether_the_endpoint_still_serves() {
        let mut s = chatting_with_an_unregistered_endpoint();

        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(s.chat_probe_dispatch, "arriving at Chat must ask");
        assert!(s.chat_probing, "and mark the question in flight");
    }

    /// An endpoint waiting at the consent gate, the registry having never
    /// heard of it. The startup tab arrival has already happened, which is
    /// what makes the gate the last chance to ask.
    fn waiting_at_the_consent_gate() -> AppState {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            false,
        );
        s.enter_tab(crate::app::ActiveTab::Chat);
        assert_eq!(
            s.chat_consent,
            ChatConsent::Pending,
            "precondition: consent has not been given"
        );
        assert!(
            !s.chat_probe_dispatch,
            "precondition: the startup arrival asked nothing, consent being pending"
        );
        s
    }

    /// Accepting is the other way in, and on this route it is the only one
    /// left: the tab arrival is spent, the registry edge never fires for an
    /// endpoint no instance holds, and the recheck cadence needs a `Down` the
    /// endpoint can only earn by being asked.
    #[test]
    fn accepting_at_the_consent_gate_asks_whether_the_endpoint_serves() {
        let mut s = waiting_at_the_consent_gate();

        s.accept_chat_consent();

        assert!(s.chat_probe_dispatch, "accepting must ask");
        assert!(s.chat_probing, "and mark the question in flight");
    }

    /// The sequence the whole feature exists for, taken the most direct way:
    /// accept an endpoint that is already dead and the registry never tracked,
    /// then send straight away without ever leaving the tab. Unasked, the
    /// verdict stays `Unknown`, the registry answers `Serving` for an endpoint
    /// it never saw, and the message goes out for real.
    #[test]
    fn a_message_sent_straight_after_accepting_a_dead_endpoint_is_refused() {
        let mut s = waiting_at_the_consent_gate();
        s.accept_chat_consent();
        answer_the_question_asked(&mut s, false);

        s.chat_input = "are you there?".into();
        s.submit_chat();

        assert!(!s.chat_dispatch, "no request may reach a silent endpoint");
        let last = s.chat.last().expect("a turn explaining the refusal");
        assert_eq!(last.role, ChatRole::Error);
        assert_eq!(last.content, ENDPOINT_DOWN_MSG);
    }

    /// Declining leaves no verdict behind, the same as every other site that
    /// stops the question it asked being about anything.
    ///
    /// Driven through the state a decline would have to arrive in to matter —
    /// an accepted chat whose endpoint has already answered silent — rather
    /// than through the gate key, which cannot reach that state today. The
    /// invariant is what is pinned: a `Down` must not survive the decline and
    /// be waiting, stale, for whoever re-enables chat with `y`.
    #[test]
    fn declining_discards_the_liveness_verdict() {
        let mut s = waiting_at_the_consent_gate();
        s.accept_chat_consent();
        answer_the_question_asked(&mut s, false);
        assert_eq!(
            s.chat_probe,
            ChatProbe::Down,
            "precondition: a verdict is standing to be discarded"
        );

        s.decline_chat_consent();

        assert_eq!(s.chat_consent, ChatConsent::Declined, "the decline lands");
        assert_eq!(
            s.chat_probe,
            ChatProbe::Unknown,
            "and takes the verdict with it"
        );
    }

    /// The case that made an earlier attempt at the above too early. With a
    /// detect in flight, `chat_llm` is still the pre-discovery address: asking
    /// it would report an endpoint the model was never on as silent, and a
    /// first silent answer sets a local-engine hunt off that the user watches
    /// fail. The detect's own accept asks once the endpoint is settled.
    #[test]
    fn accepting_while_a_detect_is_in_flight_asks_nothing_yet() {
        let mut s = waiting_at_the_consent_gate();
        s.request_detect();

        s.accept_chat_consent();

        assert_eq!(s.chat_consent, ChatConsent::Accepted, "consent still lands");
        assert!(
            !s.chat_probe_dispatch,
            "but the pre-discovery address must not be asked"
        );
    }

    /// An endpoint the registry *does* account for is left to the registry
    /// edge, which already watches it. Accepting one must behave exactly as it
    /// did before the gate asked anything — the question would otherwise land
    /// a long way ahead of the arrival that used to raise it, and hear a model
    /// still coming up as silent while the registry was about to say
    /// `Starting`.
    #[test]
    fn accepting_a_registry_tracked_endpoint_leaves_the_asking_to_the_registry() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            false,
        );
        s.apply_event(Event::InstanceDiscovered(served_instance()));
        s.enter_tab(crate::app::ActiveTab::Chat);

        s.accept_chat_consent();

        assert_eq!(s.chat_consent, ChatConsent::Accepted, "consent still lands");
        assert!(
            !s.chat_probe_dispatch,
            "a registered endpoint is the registry's to report on"
        );
    }

    /// And with an offer already on screen, for the same reason: `chat_llm` is
    /// about to be replaced by the thing the user is being asked about.
    #[test]
    fn accepting_while_an_offer_is_waiting_asks_nothing_yet() {
        let mut s = waiting_at_the_consent_gate();
        s.set_detect_result(Some(crate::llm::detected_llm_config(
            "http://127.0.0.1:13305/v1",
            Some("Llama-3.2-3B"),
        )));

        s.accept_chat_consent();

        assert!(!s.chat_probe_dispatch);
    }

    /// Arriving anywhere else must not.
    #[test]
    fn opening_another_tab_asks_nothing() {
        let mut s = chatting_with_an_unregistered_endpoint();

        s.enter_tab(crate::app::ActiveTab::Serving);

        assert!(!s.chat_probe_dispatch);
    }

    /// A cloud backend is reached through its own client, and `chat_llm` still
    /// holds the local URL a `/provider` switch replaced. Asking that URL would
    /// report a chat that never touched it dead.
    #[test]
    fn opening_the_chat_tab_on_a_cloud_backend_asks_nothing() {
        let mut s = chatting_with_an_unregistered_endpoint();
        s.active_provider = ChatProvider::Anthropic;

        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(!s.chat_probe_dispatch);
    }

    /// The offline demo backend (`--chat-mock`) is `Local` and accepted, but
    /// its `base_url` names no server at all. A request to it cannot do
    /// anything but fail, and reading that as the model having stopped left
    /// the tab refusing every message and hunting for a replacement engine —
    /// which is what broke the mock-backed e2e scenarios.
    #[test]
    fn a_backend_that_is_not_an_http_endpoint_is_never_asked() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: "mock://offline-demo".into(),
                model: "mock-agent".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        assert_eq!(s.active_provider, ChatProvider::Local, "precondition");
        assert_eq!(s.chat_consent, ChatConsent::Accepted, "precondition");

        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(
            !s.chat_probe_dispatch && !s.chat_probing,
            "there is no server here to ask"
        );
        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Serving,
            "so the offline backend stays usable"
        );
        assert!(
            s.chat.is_empty(),
            "and the empty-chat surface is what the tab shows"
        );
    }

    /// A remote gateway configured under the `Local` slot is a supported setup
    /// (`a_credentialled_endpoint_is_reported_stopped_but_never_swapped`), and
    /// the liveness request carries no credential. Asking it would put
    /// unsolicited, unauthenticated traffic on somebody else's server on every
    /// tab arrival and every recheck.
    #[test]
    fn a_remote_endpoint_is_never_asked() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: "https://gateway.example/v1".into(),
                model: "m".into(),
                model_named: true,
                api_key: Some("k".into()),
                auth_header: None,
            }),
            true,
        );
        assert_eq!(s.active_provider, ChatProvider::Local, "precondition");
        assert_eq!(s.chat_consent, ChatConsent::Accepted, "precondition");

        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(
            !s.chat_probe_dispatch && !s.chat_probing,
            "the dashboard does not probe a server that is not this machine's"
        );
    }

    /// The same, for an uncredentialled remote host: the scope is "on this
    /// machine", not "unprotected", so a key being absent does not license the
    /// request either.
    #[test]
    fn a_remote_endpoint_without_a_credential_is_never_asked_either() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: "http://10.0.0.7:8000/v1".into(),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );

        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(!s.chat_probe_dispatch && !s.chat_probing);
    }

    /// A hung service stays registered, so the registry keeps saying "serving"
    /// on every snapshot while the endpoint answers nothing. Re-asking on each
    /// of those would ask far faster than `ENDPOINT_RECHECK` allows. Only the
    /// instance *arriving* is new evidence.
    #[test]
    fn an_instance_that_stays_registered_is_not_asked_again_on_every_snapshot() {
        let mut s = chatting_with_a_served_model();
        answer_probe(&mut s, false);
        s.chat_probe_dispatch = false;

        // A later snapshot carrying the very same instance: the registry has
        // said nothing it did not already say.
        s.apply_event(Event::InstanceDiscovered(served_instance()));

        assert_eq!(
            s.chat_probe,
            ChatProbe::Down,
            "the verdict stands until something actually asks again"
        );
        assert!(
            !s.chat_probe_dispatch,
            "and no question is raised outside the recheck cadence"
        );
    }

    /// A model asked while it was still loading cannot answer, so the verdict
    /// taken then is `Down` for a reason that expires. The instance never
    /// leaves the registry, so watching only the absent→present edge left that
    /// `Down` standing against the registry's later `Serving` and reported a
    /// ready model stopped — refusing the user's messages — until the recheck
    /// cadence happened to come round.
    #[test]
    fn a_model_that_finishes_loading_clears_the_verdict_taken_while_it_was_starting() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.apply_event(Event::InstanceDiscovered(Instance {
            status: InstanceStatus::Starting { phase: None },
            ..served_instance()
        }));
        answer_probe(&mut s, false);
        s.chat_probe_dispatch = false; // event_loop consumed the arrival edge
        assert_eq!(
            s.chat_probe,
            ChatProbe::Down,
            "precondition: it was asked too early and said nothing"
        );

        // The very same instance, now up. Nothing arrived; the registry
        // changed its mind.
        s.apply_event(Event::InstanceDiscovered(served_instance()));

        assert_eq!(
            s.chat_endpoint_health(),
            ChatEndpointHealth::Serving,
            "a ready model must not be reported stopped by a verdict taken \
             before it was ready"
        );
        assert!(
            s.chat_probe_dispatch,
            "and the endpoint is asked afresh now there is something to answer"
        );
        s.chat_input = "ready?".into();
        s.submit_chat();
        assert!(s.chat_dispatch, "so the message is no longer refused");
    }

    /// The re-ask discards the verdict before asking, so an ungated one makes
    /// every repeat failure of a still-registered endpoint reach
    /// `set_chat_probe_result` looking like the first — re-running the
    /// local-engine search the `was_down` guard exists to suppress.
    #[test]
    fn a_registered_endpoint_that_keeps_failing_is_searched_only_once() {
        let mut s = chatting_with_a_served_model();
        answer_probe(&mut s, false);
        assert!(s.chat_detect_dispatch, "precondition: the first search ran");
        s.chat_detect_dispatch = false; // event_loop consumed the edge
        s.set_detect_result(None); // nothing found; clears chat_detecting

        for _ in 0..2 {
            s.apply_event(Event::InstanceDiscovered(served_instance()));
            answer_probe(&mut s, false);
        }

        assert!(
            !s.chat_detect_dispatch,
            "an endpoint already known silent must not be searched again merely \
             because its instance is still registered"
        );
    }

    /// Before consent nothing has been sent and the gate runs its own
    /// detection, so there is nothing to check.
    #[test]
    fn opening_the_chat_tab_before_consent_asks_nothing() {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{SERVED_PORT}/v1"),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            false,
        );
        assert_eq!(s.chat_consent, ChatConsent::Pending, "precondition");

        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(!s.chat_probe_dispatch);
    }

    /// Leaving and returning while the question is still outstanding must not
    /// stack a second one.
    #[test]
    fn returning_while_the_question_is_outstanding_does_not_ask_again() {
        let mut s = chatting_with_an_unregistered_endpoint();
        s.enter_tab(crate::app::ActiveTab::Chat);
        s.chat_probe_dispatch = false; // event_loop consumed the edge

        s.enter_tab(crate::app::ActiveTab::Serving);
        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(
            !s.chat_probe_dispatch,
            "a question already in flight must not be duplicated"
        );
    }

    /// Once the answer is in, a later visit asks again — a model restarted in
    /// between must be picked up.
    #[test]
    fn returning_after_an_answer_asks_again() {
        let mut s = chatting_with_an_unregistered_endpoint();
        s.enter_tab(crate::app::ActiveTab::Chat);
        s.chat_probe_dispatch = false;
        answer_probe(&mut s, false);

        s.enter_tab(crate::app::ActiveTab::Serving);
        s.enter_tab(crate::app::ActiveTab::Chat);

        assert!(s.chat_probe_dispatch);
    }

    /// Accepting a detected endpoint starts its liveness history over: the
    /// verdict that provoked the offer was about the endpoint being replaced.
    #[test]
    fn accepting_a_detected_endpoint_discards_the_old_verdict() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        assert!(s.chat_endpoint_health().blocks_send(), "precondition");

        s.set_detect_result(Some(crate::llm::LlmConfig {
            base_url: format!("http://127.0.0.1:{}/v1", SERVED_PORT + 7),
            model: "m".into(),
            model_named: true,
            api_key: None,
            auth_header: None,
        }));
        s.accept_detect_offer();

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
    }

    /// …and starting it over means *asking*, not assuming.
    ///
    /// The defect: accepting switched to the detected endpoint and left nothing
    /// asking whether it serves. The user is already on the Chat tab — accepting
    /// is a Chat-tab gesture — so no arrival follows; the recheck cadence only
    /// fires while the verdict is already `Down`; and the registry answers
    /// `Serving` for any endpoint it never tracked, which a detected engine is
    /// by construction. The tab then reported itself usable on nothing but
    /// optimism for the rest of the session, on the most direct route into the
    /// registry-blind case the whole feature exists for.
    ///
    /// The detected URL is a literal, and so is the verdict expected of a
    /// silent endpoint: deriving either from the code under test would pass
    /// whatever that code did.
    #[test]
    fn accepting_a_detected_endpoint_asks_whether_it_serves() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        s.set_detect_result(Some(crate::llm::LlmConfig {
            base_url: "http://127.0.0.1:13305/v1".to_string(),
            model: "m".to_string(),
            model_named: true,
            api_key: None,
            auth_header: None,
        }));

        s.accept_detect_offer();

        assert!(
            s.chat_probe_dispatch && s.chat_probing,
            "the accepted endpoint must be asked, with the question in flight"
        );
        // And the answer has to land on it: a detected engine that is already
        // silent reads stopped rather than staying optimistically `Serving`.
        s.chat_probe_dispatch = false; // event_loop consumed the edge
        answer_probe(&mut s, false);
        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Stopped);
        assert!(
            s.chat_endpoint_health().blocks_send(),
            "so a message to it is refused rather than dispatched"
        );
    }

    /// Likewise for an endpoint installed any other way.
    #[test]
    fn reconfiguring_the_endpoint_discards_the_old_verdict() {
        let mut s = chatting_with_an_unregistered_endpoint();
        answer_probe(&mut s, false);
        assert!(s.chat_endpoint_health().blocks_send(), "precondition");

        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: format!("http://127.0.0.1:{}/v1", SERVED_PORT + 7),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );

        assert_eq!(s.chat_endpoint_health(), ChatEndpointHealth::Serving);
    }

    #[test]
    fn detect_none_sets_message() {
        let mut s = st();
        s.request_detect();
        s.set_detect_result(None);
        assert!(!s.chat_detecting);
        assert!(s.chat_detect_offer.is_none());
        assert!(s.chat_detect_msg.is_some());
    }

    #[test]
    fn no_provider_no_key_chat_surfaces_actionable_message() {
        // Edge: agent is None (no endpoint, no provider key). Submitting chat
        // must surface a clear, ACTIONABLE message (the recovery affordances),
        // routed through `on_chat_error` as an error turn — not an error dump,
        // not a panic. This mirrors the event-loop None-agent branch, which
        // emits exactly `NO_CHAT_BACKEND_MSG`.
        let mut s = st();
        s.set_chat_config(None, false);
        assert_eq!(s.chat_consent, ChatConsent::Unavailable);
        // Drive the same surface the event loop uses for the None-agent case.
        s.on_chat_error(NO_CHAT_BACKEND_MSG.to_string());
        let last = s.chat.last().expect("an error turn was pushed");
        assert_eq!(last.role, ChatRole::Error);
        // Actionable: names both concrete recovery paths.
        assert!(
            last.content.contains("detect") && last.content.contains("/provider"),
            "empty-state must be actionable, got: {}",
            last.content
        );
        // Not a panic and not in-flight afterwards (sending cleared).
        assert!(!s.chat_sending);
    }

    // --- streamed replies ----------------------------------------------------

    /// A chat with a request already dispatched: the user turn is recorded
    /// and the spinner is up, which is the state every delta arrives into.
    fn mid_request() -> AppState {
        let mut s = st();
        s.chat.push(ChatTurn::user("how is gpu 0?"));
        s.chat_sending = true;
        s
    }

    #[test]
    fn the_first_delta_opens_an_agent_turn_and_later_ones_extend_it() {
        let mut s = mid_request();

        s.on_chat_delta("GPU 0 ".to_string());
        s.on_chat_delta("is healthy.".to_string());

        assert_eq!(
            s.chat.len(),
            2,
            "the whole answer belongs to ONE turn, however many pieces it \
             arrived in"
        );
        let last = s.chat.last().expect("the streamed turn");
        assert_eq!(last.role, ChatRole::Agent);
        assert_eq!(last.content, "GPU 0 is healthy.");
        assert!(
            s.chat_sending && s.chat_streaming(),
            "the request is still running, so a further submit is still refused"
        );
    }

    #[test]
    fn the_reply_finalises_the_streamed_turn_rather_than_doubling_it() {
        let mut s = mid_request();
        s.on_chat_delta("GPU 0 ".to_string());
        s.on_chat_delta("is healthy.".to_string());

        // What the backend returns is the WHOLE reply, annotated — not the
        // last piece of it.
        s.on_chat_reply("GPU 0 is healthy.\n⚙ via: gpu_status".to_string());

        assert_eq!(s.chat.len(), 2, "no second agent turn");
        let last = s.chat.last().expect("the finished turn");
        assert_eq!(last.content, "GPU 0 is healthy.\n⚙ via: gpu_status");
        assert!(
            !s.chat_sending && !s.chat_streaming(),
            "the request is over, so the next one starts clean"
        );
    }

    #[test]
    fn a_reply_that_never_streamed_still_appends_its_own_turn() {
        // A backend that never uses the sink must behave exactly as before.
        let mut s = mid_request();

        s.on_chat_reply("GPU 0 is healthy.".to_string());

        assert_eq!(s.chat.len(), 2);
        let last = s.chat.last().expect("the reply turn");
        assert_eq!(last.role, ChatRole::Agent);
        assert_eq!(last.content, "GPU 0 is healthy.");
        assert!(!s.chat_sending);
    }

    #[test]
    fn a_stream_that_fails_part_way_keeps_its_text_and_stops_the_spinner() {
        let mut s = mid_request();
        s.on_chat_delta("GPU 0 is ".to_string());

        s.on_chat_error("the endpoint went away".to_string());

        assert_eq!(
            s.chat.len(),
            3,
            "the partial answer is real output and stays, with the error \
             after it"
        );
        assert_eq!(s.chat[1].role, ChatRole::Agent);
        assert_eq!(s.chat[1].content, "GPU 0 is ");
        assert_eq!(s.chat[2].role, ChatRole::Error);
        assert!(
            !s.chat_sending && !s.chat_streaming(),
            "a failure mid-stream must not leave the spinner up forever"
        );
    }

    #[test]
    fn a_failure_before_any_text_leaves_no_blank_turn_above_the_error() {
        let mut s = mid_request();
        // An empty delta must not open a turn of its own.
        s.on_chat_delta(String::new());

        s.on_chat_error("backend unreachable".to_string());

        assert_eq!(
            s.chat.len(),
            2,
            "user turn then error turn, nothing between"
        );
        assert_eq!(s.chat[1].role, ChatRole::Error);
        assert!(!s.chat_sending);
    }

    /// Sibling of the case above for the branch an empty delta cannot reach:
    /// `on_chat_delta` drops `""` before a turn exists, so only a first piece
    /// that is whitespace gets as far as `on_chat_error`'s `trim().is_empty()`
    /// guard. A backend whose first chunk is a newline has still said nothing.
    #[test]
    fn a_failure_after_only_whitespace_leaves_no_blank_turn_above_the_error() {
        let mut s = mid_request();
        s.on_chat_delta(" ".to_string());
        assert_eq!(s.chat.len(), 2, "precondition: the blank turn was opened");

        s.on_chat_error("backend unreachable".to_string());

        assert_eq!(
            s.chat.len(),
            2,
            "user turn then error turn — the blank reply is dropped"
        );
        assert_eq!(s.chat[1].role, ChatRole::Error);
        assert!(!s.chat_sending && !s.chat_streaming());
    }

    #[test]
    fn a_delta_with_nothing_in_flight_is_dropped_rather_than_inventing_a_turn() {
        let mut s = st();
        s.chat.push(ChatTurn::user("how is gpu 0?"));
        s.on_chat_reply("GPU 0 is healthy.".to_string());
        let before = s.chat.len();

        // A late delta from a request that has already been finalised.
        s.on_chat_delta(" and getting hotter".to_string());

        assert_eq!(s.chat.len(), before, "no turn is created");
        assert_eq!(
            s.chat.last().expect("the reply turn").content,
            "GPU 0 is healthy.",
            "and the finished reply is not edited after the fact"
        );
    }

    // --- an unrelated Agent turn landing mid-stream ---------------------------
    //
    // Four reducers push an Agent turn whatever the in-flight state is, so any
    // of them can land between two deltas: the two below plus `on_plan_ready`
    // and `on_approval_result`. Each is reachable
    // by issuing the slash command and then asking a question before its
    // off-thread reply gets back. Covered here at the two ends of the class —
    // the one with no state of its own (`on_slash_tool_reply`) and the one
    // that pushes on both of its branches (`set_detect_result`) — since all
    // four reach `on_chat_delta` through the same `streamed_turn` predicate.

    #[test]
    fn a_slash_tool_summary_arriving_mid_stream_survives_the_rest_of_the_answer() {
        let mut s = mid_request();
        s.on_chat_delta("The GPU ".to_string());

        // `/model`'s summary comes back on its own message variant while the
        // answer is still being written.
        s.on_slash_tool_reply("model: deepseek-r1 (ready)".to_string());

        s.on_chat_delta("is busy.".to_string());
        s.on_chat_reply("The GPU is busy.\n⚙ via: gpu_status".to_string());

        assert_eq!(
            s.chat.len(),
            3,
            "user turn, the streamed answer, and the summary — nothing invented"
        );
        assert_eq!(
            s.chat[1].content, "The GPU is busy.\n⚙ via: gpu_status",
            "the whole answer belongs to the turn its first piece opened"
        );
        assert_eq!(
            s.chat[2].content, "model: deepseek-r1 (ready)",
            "the summary is neither extended by the rest of the answer nor \
             overwritten by the reply"
        );
        assert!(!s.chat_sending && !s.chat_streaming());
    }

    #[test]
    fn a_detect_result_arriving_mid_stream_survives_the_rest_of_the_answer() {
        let mut s = mid_request();
        s.chat_consent = ChatConsent::Accepted;
        s.chat_detecting = true;
        s.on_chat_delta("The GPU ".to_string());

        // `/detect` finding nothing echoes its own Agent turn.
        s.set_detect_result(None);

        s.on_chat_delta("is busy.".to_string());
        s.on_chat_reply("The GPU is busy.".to_string());

        assert_eq!(s.chat.len(), 3);
        assert_eq!(s.chat[1].content, "The GPU is busy.");
        assert!(
            s.chat[2].content.contains("no local engine found"),
            "the detect result is still readable, got: {}",
            s.chat[2].content
        );
        assert!(!s.chat_sending && !s.chat_streaming());
    }

    /// The failure path of the same interleaving: a partial answer with
    /// something else below it must not be dropped, and the fragment must not
    /// be left with no exit (AGENTS.md §3 — every pending state exits on every
    /// path).
    #[test]
    fn a_failure_after_an_interleaved_turn_keeps_the_partial_answer_in_place() {
        let mut s = mid_request();
        s.on_chat_delta("The GPU ".to_string());
        s.on_slash_tool_reply("model: deepseek-r1 (ready)".to_string());

        s.on_chat_error("the endpoint went away".to_string());

        assert_eq!(s.chat.len(), 4);
        assert_eq!(s.chat[1].content, "The GPU ", "the partial answer stays");
        assert_eq!(s.chat[2].content, "model: deepseek-r1 (ready)");
        assert_eq!(s.chat[3].role, ChatRole::Error);
        assert!(
            !s.chat_sending && !s.chat_streaming(),
            "the stream is closed out, so nothing is left pending"
        );
    }

    /// The blank-turn cleanup removes the turn the stream opened, by index —
    /// NOT whatever is last. With something else below it, dropping the last
    /// turn would delete that instead and leave the blank reply on screen.
    #[test]
    fn dropping_a_blank_streamed_turn_does_not_take_the_turn_below_it() {
        let mut s = mid_request();
        s.on_chat_delta(" ".to_string());
        s.on_slash_tool_reply("model: deepseek-r1 (ready)".to_string());

        s.on_chat_error("backend unreachable".to_string());

        assert_eq!(s.chat.len(), 3, "user turn, the summary, then the error");
        assert_eq!(s.chat[0].role, ChatRole::User);
        assert_eq!(
            s.chat[1].content, "model: deepseek-r1 (ready)",
            "the summary is not what gets dropped"
        );
        assert_eq!(s.chat[2].role, ChatRole::Error);
    }

    /// An index that outlives its turn must read as "not mine" rather than
    /// panicking or editing whatever took that slot. Emptying the transcript
    /// is the cheapest way to make one; `/clear` itself cannot get here, since
    /// `submit_chat` refuses a slash line while a request is in flight.
    #[test]
    fn an_index_outliving_its_turn_starts_the_answer_over_rather_than_panicking() {
        let mut s = mid_request();
        s.on_chat_delta("The GPU ".to_string());

        s.chat.clear();
        assert!(!s.chat_streaming(), "nothing on screen is ours any more");

        s.on_chat_delta("is busy.".to_string());
        s.on_chat_reply("The GPU is busy.".to_string());

        assert_eq!(
            s.chat.len(),
            1,
            "one turn, opened by the delta after the transcript emptied"
        );
        assert_eq!(s.chat[0].content, "The GPU is busy.");
        assert!(!s.chat_sending && !s.chat_streaming());
    }
}
