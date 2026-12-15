// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Step 提交协议。权威表和组内屏障都只在短临界区内修改。
//! 等待方订阅同一轮的最终回执，RPC 取消不会撤回已作出的决定。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use prost::Message;
use sha2::{Digest, Sha256};
use tokio::sync::watch;
use tonic::{Request, Status};

use crate::timeout::try_parse_grpc_timeout;
use crate::torchftpb::{
    AuthorizeCommitRequest, CommitCertificate, CommitDecision, GroupResult, GroupStatus,
    ManagerQuorumRequest, Phase, Quorum, QuorumMember, RecoveryDone, RecoveryMember, StepIdentity,
};

mod elastic;

pub(crate) type Receipt<T> = watch::Sender<Option<Result<T, Status>>>;
pub(crate) type Reply<T> = watch::Receiver<Option<Result<T, Status>>>;

fn pending<T>() -> Receipt<T> {
    watch::channel(None).0
}

pub(crate) async fn receive<T: Clone>(mut rx: Reply<T>) -> Result<T, Status> {
    let value = rx
        .wait_for(Option::is_some)
        .await
        .map_err(|_| Status::aborted("step was superseded"))?;
    value.clone().unwrap()
}

pub(crate) fn timeout<T>(request: &Request<T>) -> Result<Duration, Status> {
    try_parse_grpc_timeout(request.metadata())
        .ok()
        .flatten()
        .ok_or_else(|| Status::invalid_argument("L0 RPC requires a deadline"))
}

fn invalid(message: &str) -> Status {
    Status::failed_precondition(message.to_owned())
}

pub(crate) fn identity(key: &Option<StepIdentity>) -> Result<&StepIdentity, Status> {
    key.as_ref().ok_or_else(|| invalid("missing step identity"))
}

fn member(p: &QuorumMember) -> Result<&RecoveryMember, Status> {
    p.recovery
        .as_ref()
        .ok_or_else(|| invalid("missing recovery member"))
}

impl CommitCertificate {
    pub(crate) fn digest(&self) -> String {
        let mut unsigned = self.clone();
        unsigned.checksum.clear();
        format!("{:x}", Sha256::digest(unsigned.encode_to_vec()))
    }

    fn issue(key: &StepIdentity, members: Vec<String>) -> Self {
        let mut cert = Self {
            certificate_id: format!("lighthouse/{}", key.commit_id),
            run_id: key.run_id.clone(),
            incarnation_id: key.incarnation_id,
            base_step: key.base_step,
            target_step: key.base_step + 1,
            attempt_epoch: key.attempt_epoch,
            commit_id: key.commit_id.clone(),
            quorum_id: key.quorum_id,
            member_set: members,
            producer: "lighthouse".into(),
            produced_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64,
            checksum: String::new(),
        };
        cert.checksum = cert.digest();
        cert
    }
}

struct Round {
    quorum: Quorum,
    votes: HashSet<String>,
    decision: Receipt<CommitDecision>,
    vote_deadline: Option<Instant>,
    fault_time: Option<Instant>,
    acks: HashSet<String>,
    released: Receipt<()>,
}

impl Round {
    fn identity(&self) -> &StepIdentity {
        self.quorum.attempt.as_ref().unwrap()
    }

    fn includes(&self, group: &str) -> bool {
        self.quorum
            .participants
            .iter()
            .any(|p| p.replica_id == group)
    }

    fn note_fault(&mut self, elapsed_ms: u64) -> Result<(), Status> {
        if elapsed_ms >= 30_000 {
            return Err(Status::deadline_exceeded("recovery wall budget exhausted"));
        }
        let time = Instant::now()
            .checked_sub(Duration::from_millis(elapsed_ms))
            .ok_or_else(|| invalid("invalid elapsed time"))?;
        self.fault_time = Some(self.fault_time.map_or(time, |t| t.min(time)));
        Ok(())
    }
}

// 一个 Lighthouse 作业代次只允许一份初始成员表，epoch 由 Lighthouse 分配。
// 目标证书与原轮拒票分别索引。未命中时不能把 UNKNOWN 当作拒票。
pub(crate) struct CommitStore {
    elastic: Option<elastic::Membership>,
    arrivals: BTreeMap<String, QuorumMember>,
    joined: Receipt<Quorum>,
    active: Option<Round>,
    certificates: BTreeMap<i64, (Instant, CommitCertificate)>,
    closed: BTreeMap<i64, (Instant, StepIdentity)>,
}

impl Default for CommitStore {
    fn default() -> Self {
        Self {
            elastic: None,
            arrivals: BTreeMap::new(),
            joined: pending(),
            active: None,
            certificates: BTreeMap::new(),
            closed: BTreeMap::new(),
        }
    }
}

impl CommitStore {
    pub(crate) fn enabled(&self) -> bool {
        self.active.is_some() || !self.arrivals.is_empty()
    }

    fn current(&self, key: &StepIdentity) -> Result<&Round, Status> {
        self.active
            .as_ref()
            .filter(|r| r.identity() == key)
            .ok_or_else(|| invalid("stale step or conflicting quorum"))
    }

    pub(crate) fn join(
        &mut self,
        p: QuorumMember,
        count: u64,
        ttl: Duration,
    ) -> Result<Reply<Quorum>, Status> {
        let m = member(&p)?;
        if !m.supports_commit_certificate
            || m.replicas != count
            || count == 0
            || m.run_id.is_empty()
            || m.incarnation_id < 0
            || p.replica_id.is_empty()
            || p.step < 0
            || p.step == i64::MAX
            || m.commit_id.is_empty()
            || p.world_size == 0
            || p.world_size != p.reconfigure_handles.len() as u64
            || m.dirty == m.source_ready
            || m.elapsed_ms >= 15_000
        {
            return Err(invalid("unsupported L0 member, state or recovery budget"));
        }
        let phase = self
            .validate_mode(m, p.step, count)
            .map_err(invalid)
            .inspect_err(|err| {
                // 启动协商失败时，同时唤醒已到达的对端，避免它只看到会合超时。
                if self.active.is_none() && !self.arrivals.is_empty() {
                    self.joined.send_replace(Some(Err(err.clone())));
                }
            })?;
        if phase == elastic::Phase::Ready {
            return self.ready(p, ttl).map_err(invalid);
        }
        if let Some(r) = &self.active {
            let k = r.identity();
            if m.previous_epoch != k.attempt_epoch
                || !r.includes(&p.replica_id)
                || m.run_id != k.run_id
                || m.incarnation_id != k.incarnation_id
                || p.world_size != r.quorum.participants[0].world_size
                || (r.quorum.recovery_required && r.acks.len() != r.quorum.participants.len())
            {
                return Err(invalid("foreign, stale or unreleased L0 quorum"));
            }
            let d = self.lookup(k);
            if !d.vote_closed {
                return Err(invalid("previous vote is unresolved"));
            }
            let expected_id = match d.certificate.as_ref() {
                Some(cert) => &cert.commit_id,
                None => &member(&r.quorum.participants[0])?.commit_id,
            };
            if &m.commit_id != expected_id
                || p.step != k.base_step + i64::from(d.certificate.is_some())
                || (d.certificate.is_none() && !m.rejoining)
            {
                return Err(invalid("requested state conflicts with previous decision"));
            }
        } else if m.previous_epoch != 0 || m.rejoining {
            return Err(invalid("Lighthouse has no history for this incarnation"));
        }
        if let Some(other) = self.arrivals.values().next() {
            let peer = member(other)?;
            if (
                p.step,
                p.world_size,
                &m.run_id,
                m.incarnation_id,
                &m.commit_id,
            ) != (
                other.step,
                other.world_size,
                &peer.run_id,
                peer.incarnation_id,
                &peer.commit_id,
            ) {
                let e = invalid("replicas disagree about the baseline or shard count");
                self.joined.send_replace(Some(Err(e.clone())));
                return Err(e);
            }
        }
        if self
            .arrivals
            .get(&p.replica_id)
            .is_some_and(|prev| prev != &p)
        {
            return Err(invalid("conflicting duplicate quorum request"));
        }
        if m.elastic.is_some() {
            return self.arrive_elastic(p, phase, count, ttl).map_err(invalid);
        }
        let rx = self.joined.subscribe();
        self.arrivals.insert(p.replica_id.clone(), p);
        if self.arrivals.len() == count as usize {
            let result = self.install(ttl);
            self.joined.send_replace(Some(result));
            self.joined = pending();
        }
        Ok(rx)
    }

    fn install(&mut self, ttl: Duration) -> Result<Quorum, Status> {
        let participants: Vec<_> = std::mem::take(&mut self.arrivals).into_values().collect();
        let m = member(&participants[0])?;
        let base = participants[0].step;
        let changed = self.elastic.is_some()
            && self.active.as_ref().is_some_and(|r| {
                r.quorum
                    .participants
                    .iter()
                    .map(|p| &p.replica_id)
                    .ne(participants.iter().map(|p| &p.replica_id))
            });
        let required = changed
            || participants.iter().any(|p| {
                let m = p.recovery.as_ref().unwrap();
                m.rejoining || m.dirty
            });
        if !participants
            .iter()
            .any(|p| p.recovery.as_ref().unwrap().source_ready)
        {
            return Err(invalid("no published clean recovery source"));
        }
        let mut elapsed_ms = participants
            .iter()
            .map(|p| p.recovery.as_ref().unwrap().elapsed_ms)
            .max()
            .unwrap();
        let mut quorum_id = 1;
        if let Some(r) = &self.active {
            quorum_id = r.quorum.quorum_id + i64::from(required);
            if let Some(t) = r.fault_time {
                elapsed_ms = elapsed_ms.max(t.elapsed().as_millis() as u64);
            }
        }
        if elapsed_ms >= 15_000 {
            return Err(Status::deadline_exceeded(
                "recovery rendezvous budget exhausted",
            ));
        }
        let epoch = m.previous_epoch + 1;
        let attempt = StepIdentity {
            run_id: m.run_id.clone(),
            incarnation_id: m.incarnation_id,
            base_step: base,
            attempt_epoch: epoch,
            quorum_id,
            commit_id: format!("{}:{}:{}:{}", m.run_id, m.incarnation_id, base + 1, epoch),
        };
        let quorum = Quorum {
            quorum_id,
            participants,
            created: Some(SystemTime::now().into()),
            attempt: Some(attempt),
            recovery_required: required,
            elapsed_ms,
            detached: false,
            commit_certificate: self.certificates.get(&base).map(|(_, cert)| cert.clone()),
        };
        self.active = Some(Round {
            quorum: quorum.clone(),
            votes: HashSet::new(),
            decision: pending(),
            vote_deadline: None,
            fault_time: None,
            acks: HashSet::new(),
            released: pending(),
        });
        // 保留当前版本及最近 1024 步，另有最短存活时间，单调 epoch 封锁已清理的旧票。
        while self
            .certificates
            .first_key_value()
            .is_some_and(|(step, (t, _))| *step <= base - 1024 && t.elapsed() >= ttl)
        {
            self.certificates.pop_first();
        }
        while self
            .closed
            .first_key_value()
            .is_some_and(|(_, (t, k))| k.base_step < base - 1024 && t.elapsed() >= ttl)
        {
            self.closed.pop_first();
        }
        Ok(quorum)
    }

    pub(crate) fn lookup(&self, key: &StepIdentity) -> CommitDecision {
        // 证书按目标步索引，但对账必须匹配原轮。重做成功不能让旧轮的拒票变成授权。
        let certificate = self
            .certificates
            .get(&key.base_step.saturating_add(1))
            .map(|(_, cert)| cert)
            .filter(|cert| {
                cert.run_id == key.run_id
                    && cert.incarnation_id == key.incarnation_id
                    && cert.base_step == key.base_step
                    && cert.attempt_epoch == key.attempt_epoch
                    && cert.quorum_id == key.quorum_id
                    && cert.commit_id == key.commit_id
            })
            .cloned();
        let vote_closed = certificate.is_some()
            || self
                .closed
                .get(&key.attempt_epoch)
                .is_some_and(|(_, closed)| closed == key);
        CommitDecision {
            vote_closed,
            certificate,
        }
    }

    fn close(&mut self, authorize: bool) {
        let r = self.active.as_mut().unwrap();
        let key = r.identity().clone();
        if r.decision.borrow().is_some() {
            return;
        }
        let certificate = if authorize {
            let members = r
                .quorum
                .participants
                .iter()
                .map(|p| p.replica_id.clone())
                .collect();
            let cert = CommitCertificate::issue(&key, members);
            let entry = self
                .certificates
                .entry(cert.target_step)
                .or_insert((Instant::now(), cert));
            Some(entry.1.clone())
        } else {
            self.closed.insert(key.attempt_epoch, (Instant::now(), key));
            r.fault_time.get_or_insert_with(Instant::now);
            None
        };
        r.decision.send_replace(Some(Ok(CommitDecision {
            vote_closed: true,
            certificate,
        })));
    }

    pub(crate) fn tick(&mut self, heartbeats: &HashMap<String, Instant>, threshold: Duration) {
        if let Some(r) = &self.active {
            let expired = r
                .vote_deadline
                .is_some_and(|deadline| Instant::now() >= deadline);
            let lost = r.quorum.participants.iter().any(|p| {
                !heartbeats
                    .get(&p.replica_id)
                    .is_some_and(|t| t.elapsed() < threshold)
            });
            if expired || lost {
                self.close(false);
            }
        }
    }

    pub(crate) fn vote(
        &mut self,
        req: &AuthorizeCommitRequest,
        timeout: Duration,
    ) -> Result<Reply<CommitDecision>, Status> {
        let k = identity(&req.attempt)?;
        let round = self.current(k)?;
        if req.vote_commit
            && self
                .elastic
                .as_ref()
                .is_some_and(|job| k.base_step >= job.final_step)
        {
            return Err(invalid("cannot commit beyond the elastic final step"));
        }
        if !round.includes(&req.group_id)
            || (round.quorum.recovery_required
                && round.acks.len() != round.quorum.participants.len())
        {
            return Err(invalid("unknown group or missing recovery ACK"));
        }
        let r = self.active.as_mut().unwrap();
        let rx = r.decision.subscribe();
        if !req.vote_commit {
            r.note_fault(req.elapsed_ms)?;
            self.close(false);
        } else if r.decision.borrow().is_none() {
            let deadline = Instant::now() + timeout;
            r.vote_deadline = Some(r.vote_deadline.map_or(deadline, |t| t.min(deadline)));
            r.votes.insert(req.group_id.clone());
            if r.votes.len() == r.quorum.participants.len() {
                self.close(true);
            }
        }
        Ok(rx)
    }

    pub(crate) fn watch(&self, key: &StepIdentity) -> Result<Reply<CommitDecision>, Status> {
        Ok(self.current(key)?.decision.subscribe())
    }

    pub(crate) fn ack(&mut self, req: &RecoveryDone) -> Result<Reply<()>, Status> {
        let r = self.current(identity(&req.attempt)?)?;
        if !r.quorum.recovery_required
            || !r.includes(&req.group_id)
            || req.state_id != member(&r.quorum.participants[0])?.commit_id
        {
            return Err(invalid("unexpected recovery ACK"));
        }
        let r = self.active.as_mut().unwrap();
        r.acks.insert(req.group_id.clone());
        if r.acks.len() == r.quorum.participants.len() {
            r.released.send_replace(Some(Ok(())));
        }
        Ok(r.released.subscribe())
    }
}

struct Barrier {
    ranks: HashMap<i64, GroupStatus>,
    reply: Receipt<GroupResult>,
}

impl Default for Barrier {
    fn default() -> Self {
        Self {
            ranks: HashMap::new(),
            reply: pending(),
        }
    }
}

pub(crate) struct GroupState {
    joining: BTreeMap<i64, ManagerQuorumRequest>,
    quorum: Receipt<Quorum>,
    attempt: Option<StepIdentity>,
    voters: HashSet<i64>,
    vote: Receipt<CommitDecision>,
    interrupted: bool,
    barriers: HashMap<i32, Barrier>,
}

impl Default for GroupState {
    fn default() -> Self {
        Self {
            joining: BTreeMap::new(),
            quorum: pending(),
            attempt: None,
            voters: HashSet::new(),
            vote: pending(),
            interrupted: false,
            barriers: HashMap::new(),
        }
    }
}

pub(crate) fn check_rank(rank: i64, size: u64) -> Result<(), Status> {
    if rank < 0 || rank as u64 >= size {
        Err(invalid("rank outside the replica group"))
    } else {
        Ok(())
    }
}

impl GroupState {
    fn completed(&self, phase: Phase) -> Option<GroupResult> {
        let barrier = self.barriers.get(&(phase as i32))?;
        barrier.reply.borrow().as_ref()?.as_ref().ok().cloned()
    }

    pub(crate) fn join(
        &mut self,
        req: ManagerQuorumRequest,
        size: u64,
    ) -> Result<(Reply<Quorum>, Option<QuorumMember>), Status> {
        check_rank(req.group_rank, size)?;
        let m = req
            .recovery
            .as_ref()
            .ok_or_else(|| invalid("missing protocol version"))?;
        if m.previous_epoch != self.attempt.as_ref().map_or(0, |k| k.attempt_epoch)
            || req.reconfigure_handle.is_empty()
        {
            return Err(invalid("stale group quorum or missing reconfigure handle"));
        }
        if let Some(previous) = &self.attempt {
            if m.rejoining && self.completed(Phase::Failed).is_none() {
                return Err(invalid("missing group failure decision"));
            }
            // 干净重试可以沿用原基线，前滚的供体必须已由本组每个 rank 完成发布。
            if (!m.rejoining || (m.source_ready && req.step > previous.base_step))
                && self.completed(Phase::Published).is_none()
            {
                return Err(invalid("cannot advertise an unpublished step"));
            }
        }
        if let Some(prev) = self.joining.get(&req.group_rank) {
            if prev != &req {
                return Err(invalid("conflicting rank arrival"));
            }
            return Ok((self.quorum.subscribe(), None));
        }
        let mut agreed = m.clone();
        agreed.elapsed_ms = 0;
        let step = req.step;
        for other in self.joining.values() {
            let mut peer = other.recovery.clone().unwrap();
            peer.elapsed_ms = 0;
            if agreed != peer || other.step != step {
                let e = invalid("local ranks disagree about recovery state");
                self.quorum.send_replace(Some(Err(e.clone())));
                return Err(e);
            }
        }
        let rx = self.quorum.subscribe();
        self.joining.insert(req.group_rank, req);
        if self.joining.len() != size as usize {
            return Ok((rx, None));
        }
        agreed.elapsed_ms = self
            .joining
            .values()
            .map(|r| r.recovery.as_ref().unwrap().elapsed_ms)
            .max()
            .unwrap();
        let p = QuorumMember {
            step,
            world_size: size,
            recovery: Some(agreed),
            reconfigure_handles: self
                .joining
                .values()
                .map(|r| r.reconfigure_handle.clone())
                .collect(),
            ..Default::default()
        };
        Ok((rx, Some(p)))
    }

    pub(crate) fn joined(&mut self, result: Result<Quorum, Status>) {
        // 同一故障需要先报离组、再报就绪。保留原 attempt 及组内 FAILED 结果。
        if result.as_ref().is_ok_and(|q| q.detached) {
            self.quorum.send_replace(Some(result));
            self.quorum = pending();
            self.joining.clear();
            return;
        }
        let attempt = result.as_ref().ok().and_then(|q| q.attempt.clone());
        self.quorum.send_replace(Some(result));
        if let Some(k) = attempt {
            *self = Self {
                attempt: Some(k),
                ..Default::default()
            };
        }
    }

    fn validate(&self, k: &Option<StepIdentity>, rank: i64, size: u64) -> Result<(), Status> {
        check_rank(rank, size)?;
        if k.is_none() || k != &self.attempt {
            return Err(invalid("incorrect group attempt"));
        }
        Ok(())
    }

    pub(crate) fn vote(
        &mut self,
        req: &AuthorizeCommitRequest,
        size: u64,
    ) -> Result<(Reply<CommitDecision>, bool), Status> {
        self.validate(&req.attempt, req.group_rank, size)?;
        let last = self.voters.insert(req.group_rank) && self.voters.len() == size as usize;
        if !req.vote_commit {
            self.interrupted = true;
            let barrier = self.barriers.entry(Phase::Prepared as i32).or_default();
            if barrier.reply.borrow().is_none() {
                barrier.reply.send_replace(Some(Ok(GroupResult {
                    interrupted: true,
                    ..Default::default()
                })));
            }
        }
        Ok((
            self.vote.subscribe(),
            !req.vote_commit || (last && !self.interrupted),
        ))
    }

    pub(crate) fn voted(&self, key: &Option<StepIdentity>, result: Result<CommitDecision, Status>) {
        // 原始 RPC 超时后，ReportError 可带回权威决议。已确认决议不能再被覆盖。
        let replace = match self.vote.borrow().as_ref() {
            None => true,
            Some(Err(_)) => result.is_ok(),
            Some(Ok(_)) => false,
        };
        if key == &self.attempt && replace {
            self.vote.send_replace(Some(result));
        }
    }

    fn check_phase(&self, req: &GroupStatus, phase: Phase) -> Result<(), Status> {
        if phase == Phase::Recovered {
            // 该回执携带上一版的状态标识，最终由 Lighthouse 对照会合记录校验。
            return Ok(());
        }
        let key = identity(&req.attempt)?;
        if req.state_id != key.commit_id {
            return Err(invalid("status refers to a different step"));
        }
        if phase == Phase::Failed {
            return Ok(());
        }
        let decision = self.vote.borrow();
        let cert = decision
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .and_then(|d| d.certificate.as_ref());
        if !cert
            .is_some_and(|c| c.commit_id == key.commit_id && c.attempt_epoch == key.attempt_epoch)
        {
            return Err(invalid("missing local authorization"));
        }
        if phase == Phase::Finished
            && !self.completed(Phase::Failed).is_some_and(|f| {
                f.can_finish && f.recoverable && !f.dirty && !f.need_device_recovery
            })
        {
            return Err(invalid("local completion requires a clean group decision"));
        }
        if phase == Phase::Published
            && self.completed(Phase::Finished).is_none()
            && !self
                .completed(Phase::Prepared)
                .is_some_and(|r| !r.interrupted)
        {
            return Err(invalid("publication requires a completed update"));
        }
        Ok(())
    }

    pub(crate) fn sync(
        &mut self,
        req: GroupStatus,
        size: u64,
    ) -> Result<(Reply<GroupResult>, Option<RecoveryDone>), Status> {
        self.validate(&req.attempt, req.group_rank, size)?;
        let phase = Phase::try_from(req.phase).map_err(|_| invalid("unknown group phase"))?;
        self.check_phase(&req, phase)?;
        let barrier = self.barriers.entry(req.phase).or_default();
        let rx = barrier.reply.subscribe();
        if let Some(other) = barrier.ranks.get(&req.group_rank) {
            if other != &req {
                return Err(invalid("conflicting repeated group status"));
            }
            return Ok((rx, None));
        }
        if barrier.ranks.values().any(|r| r.state_id != req.state_id) {
            let error = invalid("ranks reported different state versions");
            barrier.reply.send_replace(Some(Err(error.clone())));
            return Err(error);
        }
        barrier.ranks.insert(req.group_rank, req.clone());
        if barrier.ranks.len() != size as usize || barrier.reply.borrow().is_some() {
            return Ok((rx, None));
        }
        if phase == Phase::Recovered {
            return Ok((
                rx,
                Some(RecoveryDone {
                    attempt: req.attempt,
                    group_id: String::new(),
                    state_id: req.state_id,
                }),
            ));
        }
        let result = GroupResult {
            dirty: barrier.ranks.values().any(|r| r.dirty),
            need_device_recovery: barrier.ranks.values().any(|r| r.need_device_recovery),
            recoverable: barrier.ranks.values().all(|r| r.recoverable),
            can_finish: barrier
                .ranks
                .values()
                .all(|r| r.can_finish && r.optimizer_finished == req.optimizer_finished),
            interrupted: false,
        };
        barrier.reply.send_replace(Some(Ok(result)));
        Ok((rx, None))
    }

    pub(crate) fn recovered(&self, key: &Option<StepIdentity>, result: Result<(), Status>) {
        if key == &self.attempt {
            let barrier = &self.barriers[&(Phase::Recovered as i32)];
            barrier
                .reply
                .send_replace(Some(result.map(|()| GroupResult::default())));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMEOUT: Duration = Duration::from_secs(2);

    fn replica(id: &str, previous: i64, step: i64, state: &str, dirty: bool) -> QuorumMember {
        QuorumMember {
            replica_id: id.into(),
            step,
            world_size: 1,
            reconfigure_handles: vec![id.into()],
            recovery: Some(RecoveryMember {
                protocol_version: "1".into(),
                supports_commit_certificate: true,
                run_id: "job".into(),
                incarnation_id: 3,
                previous_epoch: previous,
                commit_id: state.into(),
                dirty,
                source_ready: !dirty,
                rejoining: previous != 0,
                replicas: 2,
                elapsed_ms: 0,
                elastic: None,
            }),
            ..Default::default()
        }
    }

    async fn start(store: &mut CommitStore) -> StepIdentity {
        let a = store
            .join(replica("a", 0, 0, "baseline", false), 2, TIMEOUT)
            .unwrap();
        let b = store
            .join(replica("b", 0, 0, "baseline", false), 2, TIMEOUT)
            .unwrap();
        let q = receive(a).await.unwrap();
        assert_eq!(q, receive(b).await.unwrap());
        q.attempt.unwrap()
    }

    fn vote(k: &StepIdentity, id: &str, yes: bool) -> AuthorizeCommitRequest {
        AuthorizeCommitRequest {
            attempt: Some(k.clone()),
            group_id: id.into(),
            vote_commit: yes,
            ..Default::default()
        }
    }

    fn elastic_member(id: &str, previous: i64, phase: elastic::Phase) -> QuorumMember {
        let mut p = replica(id, previous, 0, "baseline", phase != elastic::Phase::Active);
        let m = p.recovery.as_mut().unwrap();
        m.protocol_version = "elastic/1".into();
        m.elastic = Some(crate::torchftpb::ElasticMembership {
            min_replicas: 1,
            final_step: 6,
            phase: phase as i32,
        });
        p
    }

    #[tokio::test]
    async fn elastic_negotiation_rejects_mixed_protocol_and_configuration() {
        use elastic::Phase::Active;
        for reverse in [false, true] {
            let mut store = CommitStore::default();
            let mut first = elastic_member("a", 0, Active);
            let mut last = replica("b", 0, 0, "baseline", false);
            if reverse {
                std::mem::swap(&mut first, &mut last);
            }
            let rx = store.join(first, 2, TIMEOUT).unwrap();
            assert!(store.join(last, 2, TIMEOUT).is_err());
            assert!(receive(rx).await.is_err());
        }
        for (min, end) in [(0, 6), (2, 6), (1, 7), (3, 6)] {
            let mut store = CommitStore::default();
            let mut b = elastic_member("b", 0, Active);
            let spec = b.recovery.as_mut().unwrap().elastic.as_mut().unwrap();
            spec.min_replicas = min;
            spec.final_step = end;
            let rx = store
                .join(elastic_member("a", 0, Active), 2, TIMEOUT)
                .unwrap();
            assert!(store.join(b, 2, TIMEOUT).is_err());
            assert!(receive(rx).await.is_err());
        }
    }

    #[tokio::test]
    async fn elastic_early_ready_is_fenced_until_a_new_committed_boundary() {
        use elastic::Phase::{Active, Ready, Repairing};
        let mut store = CommitStore::default();
        let initial = store
            .join(elastic_member("a", 0, Active), 2, TIMEOUT)
            .unwrap();
        assert!(initial.borrow().is_none());
        let _ = store
            .join(elastic_member("b", 0, Active), 2, TIMEOUT)
            .unwrap();
        let key = receive(initial).await.unwrap().attempt.unwrap();
        let departing = elastic_member("a", 1, Repairing);
        assert!(store.join(departing.clone(), 2, TIMEOUT).is_err());
        let _ = store.vote(&vote(&key, "a", false), TIMEOUT).unwrap();
        let ready = elastic_member("a", 1, Ready);
        assert!(store.join(ready.clone(), 2, TIMEOUT).is_err());
        let ack = store.join(departing, 2, TIMEOUT).unwrap();
        assert!(receive(ack).await.unwrap().detached);
        let mut foreign = ready.clone();
        foreign.address = "another process".into();
        assert!(store.join(foreign, 2, TIMEOUT).is_err());
        let mut stale = ready.clone();
        stale.recovery.as_mut().unwrap().previous_epoch = 0;
        assert!(store.join(stale, 2, TIMEOUT).is_err());
        let waiting = store.join(ready.clone(), 2, TIMEOUT).unwrap();
        let next = store
            .join(elastic_member("b", 1, Active), 2, TIMEOUT)
            .unwrap();
        let reduced = receive(next).await.unwrap();
        assert_eq!(reduced.participants.len(), 1);
        assert_eq!(reduced.participants[0].replica_id, "b");
        assert!(reduced.recovery_required && waiting.borrow().is_none());
        let key = reduced.attempt.unwrap();
        assert!(store.vote(&vote(&key, "b", true), TIMEOUT).is_err());
        let mut done = RecoveryDone {
            attempt: Some(key.clone()),
            group_id: "a".into(),
            state_id: "baseline".into(),
        };
        assert!(store.ack(&done).is_err());
        done.group_id = "b".into();
        receive(store.ack(&done).unwrap()).await.unwrap();
        assert!(store.vote(&vote(&key, "a", true), TIMEOUT).is_err());
        let votes = store.vote(&vote(&key, "b", true), TIMEOUT).unwrap();
        let cert = receive(votes).await.unwrap().certificate.unwrap();
        assert_eq!(cert.member_set, ["b"]);
        let mut published = elastic_member("b", 2, Active);
        published.step = 1;
        let m = published.recovery.as_mut().unwrap();
        m.commit_id.clone_from(&cert.commit_id);
        m.rejoining = false;
        let joined = store.join(published, 2, TIMEOUT).unwrap();
        let restored = receive(waiting).await.unwrap();
        assert_eq!(restored, receive(joined).await.unwrap());
        assert_eq!(restored.commit_certificate, Some(cert));
        assert_eq!(restored.quorum_id, 3);
        assert!(restored.recovery_required);
        assert_eq!(restored.participants[0].step, 1);
        assert!(member(&restored.participants[0]).unwrap().dirty);
        assert!(store.join(ready, 2, TIMEOUT).is_err());
    }

    #[tokio::test]
    async fn elastic_unannounced_absence_cannot_shrink_or_supply_state() {
        use elastic::Phase::{Active, Ready, Repairing};
        let mut store = CommitStore::default();
        let first = store
            .join(elastic_member("a", 0, Active), 2, TIMEOUT)
            .unwrap();
        let _ = store
            .join(elastic_member("b", 0, Active), 2, TIMEOUT)
            .unwrap();
        let key = receive(first).await.unwrap().attempt.unwrap();
        store.tick(&HashMap::new(), TIMEOUT);
        assert!(store.lookup(&key).vote_closed);
        let _ = store
            .join(elastic_member("a", 1, Repairing), 2, TIMEOUT)
            .unwrap();
        let rx = store
            .join(elastic_member("a", 1, Ready), 2, TIMEOUT)
            .unwrap();
        assert!(rx.borrow().is_none());
        assert!(
            store
                .join(elastic_member("b", 1, Repairing), 2, TIMEOUT)
                .is_err()
        );
        assert!(
            receive(rx)
                .await
                .unwrap_err()
                .message()
                .contains("no published")
        );
        assert!(store.certificates.is_empty());
    }

    #[tokio::test]
    async fn all_members_must_vote_for_larger_synchronous_jobs() {
        let mut store = CommitStore::default();
        let count = 12;
        let mut arrival = None;
        for index in (0..count).rev() {
            let name = format!("step_{index:02}");
            let mut p = replica(&name, 0, 0, "baseline", false);
            p.recovery.as_mut().unwrap().replicas = count;
            arrival = Some(store.join(p, count, TIMEOUT).unwrap());
        }
        let key = receive(arrival.unwrap()).await.unwrap().attempt.unwrap();
        for index in 0..count {
            assert!(!store.lookup(&key).vote_closed);
            let name = format!("step_{index:02}");
            let _ = store.vote(&vote(&key, &name, true), TIMEOUT).unwrap();
        }
        let cert = store.lookup(&key).certificate.unwrap();
        assert_eq!(cert.member_set.len(), count as usize);
        assert_eq!(cert.member_set[10], "step_10");
    }

    #[tokio::test]
    async fn duplicate_votes_cannot_sign_or_revoke_a_certificate() {
        let mut store = CommitStore::default();
        let key = start(&mut store).await;
        let watch = store.watch(&key).unwrap();
        let first = store.vote(&vote(&key, "a", true), TIMEOUT).unwrap();
        let second = store.vote(&vote(&key, "a", true), TIMEOUT).unwrap();
        assert!(!store.lookup(&key).vote_closed);
        assert!(store.vote(&vote(&key, "c", true), TIMEOUT).is_err());
        let last = store.vote(&vote(&key, "b", true), TIMEOUT).unwrap();
        let cert = receive(last).await.unwrap().certificate.unwrap();
        assert_eq!(cert.target_step, 1);
        assert_eq!(cert.member_set, ["a", "b"]);
        assert_eq!(cert.digest(), cert.checksum);
        let late = store.vote(&vote(&key, "a", false), TIMEOUT).unwrap();
        for reply in [watch, first, second, late] {
            assert_eq!(
                receive(reply).await.unwrap().certificate.as_ref(),
                Some(&cert)
            );
        }
        let mut wrong = key.clone();
        wrong.incarnation_id += 1;
        assert!(!store.lookup(&wrong).vote_closed);
        assert_eq!(store.certificates.len(), 1);
    }

    #[tokio::test]
    async fn rejected_round_is_fenced_until_bilateral_recovery_ack() {
        let mut store = CommitStore::default();
        let k = start(&mut store).await;
        let waiting = store.vote(&vote(&k, "a", true), TIMEOUT).unwrap();
        let rejected = store.vote(&vote(&k, "b", false), TIMEOUT).unwrap();
        let late = store.vote(&vote(&k, "b", true), TIMEOUT).unwrap();
        for rx in [waiting, rejected, late] {
            let result = receive(rx).await.unwrap();
            assert!(result.vote_closed && result.certificate.is_none());
        }
        let mut wrong = k.clone();
        wrong.quorum_id += 1;
        assert!(!store.lookup(&wrong).vote_closed);
        let _ = store
            .join(replica("a", 1, 0, "baseline", false), 2, TIMEOUT)
            .unwrap();
        let b = store
            .join(replica("b", 1, 0, "baseline", true), 2, TIMEOUT)
            .unwrap();
        let q = receive(b).await.unwrap();
        assert_eq!(q.quorum_id, 2);
        let next = q.attempt.unwrap();
        assert_eq!((next.base_step, next.attempt_epoch), (0, 2));
        assert!(store.vote(&vote(&k, "a", true), TIMEOUT).is_err());
        let mut ack = RecoveryDone {
            attempt: Some(next.clone()),
            group_id: "a".into(),
            state_id: "baseline".into(),
        };
        let first = store.ack(&ack).unwrap();
        let _ = store.ack(&ack).unwrap();
        assert!(store.vote(&vote(&next, "a", true), TIMEOUT).is_err());
        ack.group_id = "b".into();
        let _ = store.ack(&ack).unwrap();
        receive(first).await.unwrap();
        assert!(store.vote(&vote(&next, "a", true), TIMEOUT).is_ok());
        let signed = store.vote(&vote(&next, "b", true), TIMEOUT).unwrap();
        let cert = receive(signed).await.unwrap().certificate.unwrap();
        assert_eq!(store.lookup(&next).certificate, Some(cert));
        // 同一目标步第二次尝试已获授权，第一次尝试仍然只可查到自己的拒票。
        let rejected = store.lookup(&k);
        assert!(rejected.vote_closed && rejected.certificate.is_none());
        assert!(!store.lookup(&wrong).vote_closed);
        let mut foreign = next.clone();
        foreign.commit_id.push_str("-other");
        assert!(!store.lookup(&foreign).vote_closed);
        let mut stale = next.clone();
        stale.quorum_id -= 1;
        assert!(!store.lookup(&stale).vote_closed);
        let mut unrelated = next.clone();
        unrelated.attempt_epoch += 1;
        assert!(!store.lookup(&unrelated).vote_closed);
    }

    #[tokio::test]
    async fn no_source_and_unnegotiated_membership_are_rejected() {
        let mut store = CommitStore::default();
        let mut old = replica("a", 0, 0, "baseline", true);
        old.recovery.as_mut().unwrap().protocol_version = "0".into();
        assert!(store.join(old, 2, TIMEOUT).is_err());
        assert!(
            store
                .join(replica("a", 1, 0, "baseline", false), 2, TIMEOUT)
                .is_err()
        );
        let a = store
            .join(replica("a", 0, 0, "baseline", true), 2, TIMEOUT)
            .unwrap();
        let b = store
            .join(replica("b", 0, 0, "baseline", true), 2, TIMEOUT)
            .unwrap();
        for rx in [a, b] {
            assert!(
                receive(rx)
                    .await
                    .unwrap_err()
                    .message()
                    .contains("no published")
            );
        }
    }

    #[tokio::test]
    async fn lost_heartbeat_closes_vote_and_wakes_watcher() {
        let mut store = CommitStore::default();
        let k = start(&mut store).await;
        let rx = store.watch(&k).unwrap();
        let _ = store.vote(&vote(&k, "a", true), TIMEOUT).unwrap();
        store.tick(&HashMap::from([("a".to_string(), Instant::now())]), TIMEOUT);
        let decision = receive(rx).await.unwrap();
        assert!(decision.vote_closed);
        assert!(decision.certificate.is_none());
    }

    #[tokio::test]
    async fn publication_requires_the_original_certificate_and_completed_group_update() {
        let mut store = CommitStore::default();
        let key = start(&mut store).await;
        let mut group = GroupState {
            attempt: Some(key.clone()),
            ..Default::default()
        };
        let mut status = GroupStatus {
            attempt: Some(key.clone()),
            phase: Phase::Prepared as i32,
            state_id: key.commit_id.clone(),
            ..Default::default()
        };
        assert!(group.sync(status.clone(), 1).is_err());
        let decision = CommitDecision {
            vote_closed: true,
            certificate: Some(CommitCertificate::issue(&key, vec!["a".into(), "b".into()])),
        };
        group.voted(
            &status.attempt,
            Err(Status::deadline_exceeded("reply lost")),
        );
        group.voted(&status.attempt, Ok(decision));
        status.phase = Phase::Published as i32;
        assert!(group.sync(status.clone(), 1).is_err());
        let join = ManagerQuorumRequest {
            recovery: Some(RecoveryMember {
                previous_epoch: key.attempt_epoch,
                source_ready: true,
                ..Default::default()
            }),
            step: 1,
            reconfigure_handle: "handle".into(),
            ..Default::default()
        };
        assert!(group.join(join.clone(), 1).is_err());
        status.phase = Phase::Prepared as i32;
        status.state_id = "foreign".into();
        assert!(group.sync(status.clone(), 1).is_err());
        status.state_id = key.commit_id;
        let (rx, _) = group.sync(status.clone(), 1).unwrap();
        assert!(!receive(rx).await.unwrap().interrupted);
        status.phase = Phase::Published as i32;
        let (rx, _) = group.sync(status.clone(), 1).unwrap();
        receive(rx).await.unwrap();
        let (_, next) = group.join(join, 1).unwrap();
        assert!(next.is_some());
    }

    #[tokio::test]
    async fn interrupted_ranks_at_different_update_stages_cannot_finish_locally() {
        let mut store = CommitStore::default();
        let key = start(&mut store).await;
        let mut group = GroupState {
            attempt: Some(key.clone()),
            ..Default::default()
        };
        let mut status = GroupStatus {
            attempt: Some(key.clone()),
            phase: Phase::Prepared as i32,
            state_id: key.commit_id.clone(),
            can_finish: true,
            recoverable: true,
            optimizer_finished: true,
            ..Default::default()
        };
        group.voted(
            &status.attempt,
            Ok(CommitDecision {
                vote_closed: true,
                certificate: Some(CommitCertificate::issue(&key, vec!["a".into(), "b".into()])),
            }),
        );
        let (rx, _) = group.sync(status.clone(), 2).unwrap();
        let _ = group.vote(&vote(&key, "a", false), 2).unwrap();
        assert!(receive(rx).await.unwrap().interrupted);
        status.phase = Phase::Published as i32;
        assert!(group.sync(status.clone(), 2).is_err());
        status.phase = Phase::Failed as i32;
        let (rx, _) = group.sync(status.clone(), 2).unwrap();
        status.group_rank = 1;
        status.optimizer_finished = false;
        let _ = group.sync(status.clone(), 2).unwrap();
        assert!(!receive(rx).await.unwrap().can_finish);
        status.phase = Phase::Finished as i32;
        assert!(group.sync(status, 2).is_err());
    }

    #[tokio::test]
    async fn failure_barrier_requires_each_rank_and_keeps_device_and_dirty_separate() {
        let mut store = CommitStore::default();
        let key = start(&mut store).await;
        let mut group = GroupState {
            attempt: Some(key.clone()),
            ..Default::default()
        };
        let mut status = GroupStatus {
            state_id: key.commit_id.clone(),
            attempt: Some(key),
            group_rank: 0,
            phase: Phase::Failed as i32,
            need_device_recovery: true,
            recoverable: true,
            can_finish: true,
            ..Default::default()
        };
        let (rx, _) = group.sync(status.clone(), 2).unwrap();
        let _ = group.sync(status.clone(), 2).unwrap();
        assert!(rx.borrow().is_none());
        status.group_rank = 1;
        status.need_device_recovery = false;
        status.recoverable = false;
        let _ = group.sync(status, 2).unwrap();
        let flags = receive(rx).await.unwrap();
        assert!(flags.need_device_recovery && flags.can_finish);
        assert!(!flags.recoverable && !flags.dirty);
    }
}
