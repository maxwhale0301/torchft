// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! 只在提交边界改变参与组。离组声明仍算作原轮的一次到达，不能用心跳超时推断离组。
//! 就绪请求独立等候，由下一轮的发布者决定实际传输版本。

use super::{CommitStore, Quorum, QuorumMember, Receipt, RecoveryMember, Reply, invalid, pending};
use std::{collections::BTreeMap, time::Duration};
use tokio::sync::watch;

pub(super) use crate::torchftpb::elastic_membership::Phase;

struct Repair {
    departing: QuorumMember,
    ready: Option<QuorumMember>,
    reply: Receipt<Quorum>,
}

pub(super) struct Membership {
    floor: u64,
    pub(super) final_step: i64,
    repairs: BTreeMap<String, Repair>,
}

impl CommitStore {
    pub(super) fn validate_mode(
        &self,
        m: &RecoveryMember,
        step: i64,
        count: u64,
    ) -> Result<Phase, &'static str> {
        let Some(e) = &m.elastic else {
            return if m.protocol_version == "1" && self.elastic.is_none() {
                Ok(Phase::Active)
            } else {
                Err("inconsistent L0 protocol or recovery mode")
            };
        };
        if m.protocol_version != "elastic/1"
            || e.min_replicas == 0
            || e.min_replicas > count
            || e.final_step <= 0
            || step > e.final_step
            || match &self.elastic {
                Some(job) => (e.min_replicas, e.final_step) != (job.floor, job.final_step),
                None => self.enabled(),
            }
        {
            return Err("inconsistent elastic recovery configuration");
        }
        let phase = Phase::try_from(e.phase).map_err(|_| "unknown elastic phase")?;
        if phase != Phase::Active && (!m.rejoining || !m.dirty || self.active.is_none()) {
            return Err("elastic repair requires a failed attempt");
        }
        Ok(phase)
    }

    pub(super) fn arrive_elastic(
        &mut self,
        p: QuorumMember,
        phase: Phase,
        count: u64,
        ttl: Duration,
    ) -> Result<Reply<Quorum>, &'static str> {
        let config = p
            .recovery
            .as_ref()
            .and_then(|m| m.elastic.as_ref())
            .ok_or("missing elastic recovery configuration")?;
        let job = self.elastic.get_or_insert_with(|| Membership {
            floor: config.min_replicas,
            final_step: config.final_step,
            repairs: BTreeMap::new(),
        });
        let id = p.replica_id.clone();
        let rx = if phase == Phase::Repairing {
            job.repairs.entry(id.clone()).or_insert_with(|| Repair {
                departing: p.clone(),
                ready: None,
                reply: pending(),
            });
            watch::channel(Some(Ok(Quorum {
                detached: true,
                ..Default::default()
            })))
            .1
        } else {
            self.joined.subscribe()
        };
        self.arrivals.insert(id, p);
        let expected = self
            .active
            .as_ref()
            .map_or(count as usize, |r| r.quorum.participants.len());
        if self.arrivals.len() == expected {
            self.install_elastic(ttl)?;
        }
        Ok(rx)
    }

    pub(super) fn ready(
        &mut self,
        p: QuorumMember,
        ttl: Duration,
    ) -> Result<Reply<Quorum>, &'static str> {
        let repair = self
            .elastic
            .as_mut()
            .and_then(|job| job.repairs.get_mut(&p.replica_id))
            .ok_or("no outstanding repair for this group")?;
        // 修复可能重建设备句柄，离组时的版本、epoch、进程身份都必须保持原样。
        let mut expected = repair.departing.clone();
        expected
            .reconfigure_handles
            .clone_from(&p.reconfigure_handles);
        let m = expected.recovery.as_mut().unwrap();
        m.elapsed_ms = p
            .recovery
            .as_ref()
            .ok_or("missing recovery member")?
            .elapsed_ms;
        m.elastic.as_mut().unwrap().phase = Phase::Ready as i32;
        if p != expected || repair.ready.as_ref().is_some_and(|prev| prev != &p) {
            return Err("stale or conflicting elastic repair");
        }
        repair.ready = Some(p);
        let rx = repair.reply.subscribe();
        if self.arrivals.len() == self.active.as_ref().unwrap().quorum.participants.len() {
            self.install_elastic(ttl)?;
        }
        Ok(rx)
    }

    fn install_elastic(&mut self, ttl: Duration) -> Result<(), &'static str> {
        let job = self.elastic.as_mut().unwrap();
        let publisher = self.arrivals.values().find_map(|p| {
            let m = p.recovery.as_ref()?;
            (m.source_ready && !job.repairs.contains_key(&p.replica_id)).then_some((p.step, m))
        });
        let Some((step, published)) = publisher else {
            let message = "no published clean recovery source";
            self.joined.send_replace(Some(Err(invalid(message))));
            for repair in job.repairs.values() {
                repair.reply.send_replace(Some(Err(invalid(message))));
            }
            return Err(message);
        };
        let active = self
            .arrivals
            .keys()
            .filter(|id| !job.repairs.contains_key(*id))
            .count();
        let last = step == job.final_step;
        // 达到下限后先让健康组训练。末步必须等齐，否则最后一次写盘会缺少本地游标。
        let returning: Vec<_> = job
            .repairs
            .iter()
            .filter(|(id, repair)| {
                repair.ready.is_some()
                    && (last || active < job.floor as usize || !self.arrivals.contains_key(*id))
            })
            .map(|(id, _)| id.clone())
            .collect();
        if active + returning.len() < job.floor as usize
            || (last && returning.len() != job.repairs.len())
        {
            return Ok(());
        }
        let epoch = published.previous_epoch;
        let state_id = published.commit_id.clone();
        self.arrivals.retain(|id, _| !job.repairs.contains_key(id));
        let mut replies = Vec::new();
        for id in returning {
            let repair = job.repairs.remove(&id).unwrap();
            let mut target = repair.ready.unwrap();
            target.step = step;
            let m = target.recovery.as_mut().unwrap();
            m.previous_epoch = epoch;
            m.commit_id.clone_from(&state_id);
            m.elapsed_ms = 0;
            replies.push(repair.reply);
            self.arrivals.insert(id, target);
        }
        let result = self.install(ttl);
        for reply in replies {
            reply.send_replace(Some(result.clone()));
        }
        self.joined.send_replace(Some(result));
        self.joined = pending();
        Ok(())
    }
}
