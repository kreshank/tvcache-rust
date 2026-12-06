//! The live server running a CachePolicy (and admission gate) through the request handler.
use std::sync::Arc;
use tokio::sync::Mutex;
use tvcache::{
    live_policy::{self, LiveEngine},
    policy::{
        admission::{AdmissionModel, FORMAT},
        features::{FeatureSet, RICH_NAMES},
        mlp::{Activation, Layer, MlpModel, Output},
    },
    request_handler::RequestHandler,
    tvcache::TVCache,
    types::{CacheSharedObject, Request, Response, SandboxEvictionRecord},
};

/// Fixed per-node bytes on top of key, value and sandbox id (see Node::update_size_in_bytes).
const OVERHEAD: usize = 33;

struct Server {
    handler: RequestHandler,
    cache: CacheSharedObject,
    engine: LiveEngine,
}

fn server(policy: &str, admission: Option<&str>, capacity: u64) -> Server {
    let cache: CacheSharedObject = Arc::new(Mutex::new(TVCache::new()));
    let engine = Arc::new(Mutex::new(
        live_policy::build(policy, None, admission, capacity).unwrap(),
    ));
    let handler = RequestHandler::new(Arc::clone(&cache), Some(Arc::clone(&engine)));
    Server {
        handler,
        cache,
        engine,
    }
}

fn path(keys: &[&str]) -> Vec<String> {
    keys.iter().map(|k| k.to_string()).collect()
}

/// A value that makes a one-character key's node exactly `bytes` long.
fn value_for(bytes: usize) -> String {
    "v".repeat(bytes - 1 - OVERHEAD)
}

impl Server {
    async fn insert(
        &self,
        task: &str,
        keys: &[&str],
        value: Option<&str>,
        sandbox: Option<&str>,
    ) -> (bool, bool) {
        self.insert_ttl(task, keys, value, sandbox, None).await
    }

    async fn insert_ttl(
        &self,
        task: &str,
        keys: &[&str],
        value: Option<&str>,
        sandbox: Option<&str>,
        ttl: Option<u32>,
    ) -> (bool, bool) {
        let response = self
            .handler
            .execute_request(Request::Insert {
                task_id: task.into(),
                path: path(keys),
                value: value.map(String::from),
                sandbox_id: sandbox.map(String::from),
                runtime: 10,
                ttl,
                ttl_present: ttl.is_some(),
            })
            .await;
        match response {
            Response::InsertResult {
                value_inserted,
                sandbox_inserted,
            } => (value_inserted, sandbox_inserted),
            _ => panic!("expected an insert result"),
        }
    }

    async fn find(&self, task: &str, keys: &[&str]) -> Option<String> {
        match self
            .handler
            .execute_request(Request::Find {
                task_id: task.into(),
                path: path(keys),
            })
            .await
        {
            Response::FindResult { value, .. } => value,
            _ => panic!("expected a find result"),
        }
    }

    async fn drained(&self) -> Vec<String> {
        match self
            .handler
            .execute_request(Request::DrainReclaimableSandboxes)
            .await
        {
            Response::ReclaimableSandboxes { sandboxes } => {
                sandboxes.into_iter().map(|s| s.sandbox_id).collect()
            }
            _ => panic!("expected reclaimable sandboxes"),
        }
    }

    /// (bytes, nodes) summed over every task graph.
    async fn graph_totals(&self) -> (u64, u64) {
        let entries = self.cache.lock().await.entries_snapshot();
        let mut totals = (0, 0);
        for (_, tcg) in entries {
            let tcg = tcg.lock().await;
            totals.0 += tcg.size_in_bytes;
            totals.1 += tcg.number_of_nodes as u64;
        }
        totals
    }

    async fn assert_consistent(&self, capacity: u64) {
        let (bytes, nodes) = self.graph_totals().await;
        let engine = self.engine.lock().await;
        assert_eq!(engine.used(), bytes, "engine bytes must equal graph bytes");
        assert_eq!(
            engine.residents() as u64,
            nodes,
            "engine entries must equal graph nodes"
        );
        assert!(
            engine.used() <= capacity,
            "usage {} over budget {capacity}",
            engine.used()
        );
    }
}

#[tokio::test]
async fn lru_evicts_least_recently_used_and_a_hit_refreshes() {
    let s = server("lru", None, 300);
    let v = value_for(100);
    for key in ["a", "b", "c"] {
        assert_eq!(s.insert("t", &[key], Some(&v), None).await, (true, false));
    }
    assert!(s.find("t", &["a"]).await.is_some());
    s.insert("t", &["d"], Some(&v), None).await;
    assert!(
        s.find("t", &["b"]).await.is_none(),
        "b was least recently used"
    );
    for key in ["a", "c", "d"] {
        assert!(s.find("t", &[key]).await.is_some(), "{key} should stay");
    }
    s.assert_consistent(300).await;
}

#[tokio::test]
async fn second_gate_skips_first_insert_and_caches_the_second() {
    let s = server("lru", Some("second"), 10_000);
    assert_eq!(s.insert("t", &["a"], Some("x"), None).await, (false, false));
    assert!(s.find("t", &["a"]).await.is_none());
    assert_eq!(s.insert("t", &["a"], Some("x"), None).await, (true, false));
    assert_eq!(s.find("t", &["a"]).await.as_deref(), Some("x"));
    s.assert_consistent(10_000).await;
}

#[tokio::test]
async fn second_gate_counts_each_entry_when_requests_interleave() {
    let s = server("lru", Some("second"), 10_000);
    // Other tasks' requests land between a rollout's miss and its insert.
    assert!(s.find("t1", &["a"]).await.is_none());
    assert!(s.find("t2", &["a"]).await.is_none());
    assert_eq!(
        s.insert("t1", &["a"], Some("x"), None).await,
        (false, false)
    );
    assert_eq!(
        s.insert("t2", &["a"], Some("x"), None).await,
        (false, false)
    );
    assert!(s.find("t2", &["a"]).await.is_none());
    assert!(s.find("t1", &["a"]).await.is_none());
    assert_eq!(s.insert("t2", &["a"], Some("x"), None).await, (true, false));
    assert_eq!(s.insert("t1", &["a"], Some("x"), None).await, (true, false));
}

fn constant_model(bias: f64, threshold: f64) -> AdmissionModel {
    let n = RICH_NAMES.len();
    AdmissionModel {
        format: FORMAT.into(),
        threshold,
        horizon: 1000,
        model: MlpModel {
            format: tvcache::policy::mlp::FORMAT.into(),
            name: "const".into(),
            features: FeatureSet::Rich,
            feature_names: RICH_NAMES.iter().map(|s| s.to_string()).collect(),
            input_mean: vec![0.0; n],
            input_std: vec![1.0; n],
            layers: vec![Layer {
                weight: vec![vec![0.0; n]],
                bias: vec![bias],
                activation: Activation::None,
            }],
            output: Output::Score,
            protect_incoming: false,
            max_candidates: None,
            metadata: serde_json::Value::Null,
        },
    }
}

#[tokio::test]
async fn learned_gate_follows_its_threshold() {
    let dir = std::env::temp_dir().join(format!("tvcache-live-gate-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (bias, admitted) in [(5.0, true), (-5.0, false)] {
        let file = dir.join(format!("bias{bias}.json"));
        serde_json::to_writer(
            std::fs::File::create(&file).unwrap(),
            &constant_model(bias, 0.5),
        )
        .unwrap();
        let s = server("lru", Some(&format!("learned:{}", file.display())), 10_000);
        assert_eq!(
            s.insert("t", &["a"], Some("x"), None).await.0,
            admitted,
            "bias {bias}"
        );
        assert_eq!(s.find("t", &["a"]).await.is_some(), admitted);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn child_of_a_rejected_parent_is_not_cached() {
    let s = server("lru", Some("second"), 10_000);
    assert_eq!(s.insert("t", &["a"], Some("x"), None).await, (false, false));
    assert_eq!(
        s.insert("t", &["a", "b"], Some("y"), None).await,
        (false, false)
    );
    let engine = s.engine.lock().await;
    assert_eq!(engine.stats().bypassed_missing_parent, 1);
    assert_eq!(engine.used(), 0);
}

#[tokio::test]
async fn oversized_insert_is_refused_and_changes_nothing() {
    let s = server("lru", None, 50);
    assert_eq!(
        s.insert("t", &["a"], Some(&value_for(100)), None).await,
        (false, false)
    );
    assert_eq!(s.graph_totals().await, (0, 0));
    assert_eq!(s.engine.lock().await.used(), 0);
}

#[tokio::test]
async fn evicted_sandbox_is_handed_back_for_deletion() {
    let s = server("lru", None, 250);
    let v = value_for(100);
    assert_eq!(
        s.insert("t", &["a"], Some(&v), Some("sb1")).await,
        (true, true)
    );
    s.insert("t", &["b"], Some(&v), None).await;
    s.insert("t", &["c"], Some(&v), None).await;
    assert!(s.find("t", &["a"]).await.is_none());
    assert_eq!(s.drained().await, vec!["sb1".to_string()]);
    s.assert_consistent(250).await;
}

#[tokio::test]
async fn ttl_expiry_frees_engine_bytes() {
    let s = server("lru", None, 10_000);
    s.insert_ttl("t", &["a"], Some("x"), None, Some(1)).await;
    s.insert("t", &["a", "b"], Some("y"), None).await;
    s.insert("t", &["c"], Some("z"), None).await;
    {
        let tcg = s.cache.lock().await.peek_tcg("t").unwrap();
        tcg.lock()
            .await
            .root
            .children
            .get_mut("a")
            .unwrap()
            .inserted_at_seconds = 0;
    }
    s.engine.lock().await.expire(&s.cache).await;
    assert!(s.find("t", &["a", "b"]).await.is_none());
    assert!(s.find("t", &["c"]).await.is_some());
    let engine = s.engine.lock().await;
    assert_eq!(engine.residents(), 1);
    assert_eq!(engine.stats().expired_entries, 2);
    drop(engine);
    s.assert_consistent(10_000).await;
}

/// Small deterministic generator so the mix is reproducible without a dependency.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

#[tokio::test]
async fn random_operations_keep_engine_and_graph_in_step() {
    for (policy, admission) in [("lru", None), ("lfu", Some("second")), ("fifo", None)] {
        let capacity = 2_000;
        let s = server(policy, admission, capacity);
        let mut rng = Lcg(7);
        let keys = ["a", "b", "c", "d"];
        let mut sandbox = 0;
        for _ in 0..3_000 {
            let task = ["t1", "t2"][rng.below(2) as usize];
            let depth = 1 + rng.below(3) as usize;
            let p: Vec<&str> = (0..depth).map(|_| keys[rng.below(4) as usize]).collect();
            match rng.below(5) {
                0 | 1 => {
                    s.find(task, &p).await;
                }
                2 | 3 => {
                    let value = (rng.below(4) != 0).then(|| "v".repeat(rng.below(300) as usize));
                    let sb = (rng.below(4) == 0).then(|| {
                        sandbox += 1;
                        format!("sb{sandbox}")
                    });
                    s.insert(task, &p, value.as_deref(), sb.as_deref()).await;
                }
                _ => {
                    let records = vec![SandboxEvictionRecord {
                        task_id: task.into(),
                        sandbox_path: path(&p),
                        sandbox_id: format!("sb{}", rng.below(sandbox + 1)),
                    }];
                    s.handler
                        .execute_request(Request::MarkSandboxesEvicted {
                            sandbox_eviction_records: records,
                        })
                        .await;
                }
            }
            s.assert_consistent(capacity).await;
        }
        assert!(
            s.engine.lock().await.stats().evicted_entries > 0,
            "{policy} never evicted"
        );
    }
}
