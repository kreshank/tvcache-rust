mod cache_policy_enforcer;
mod eviction;
#[allow(dead_code)]
mod live_policy;
#[allow(dead_code)]
mod policy;
mod protocol_primitives;
mod request_handler;
mod tcg;
mod tvcache;
mod types;
mod utils;

use std::sync::Arc;
use std::{env, io};

use eviction::{EvictionPolicyConfig, EvictionPolicyName};
use request_handler::RequestHandler;
use tokio::{net::TcpListener, sync::Mutex};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use tvcache::TVCache;
use types::CacheSharedObject;

#[tokio::main]
async fn main() -> io::Result<()> {
    init_tracing();

    let bind = env::var("TVCACHE_BIND").unwrap_or_else(|_| "0.0.0.0:7878".into());
    let listener = TcpListener::bind(&bind).await?;
    let mut eviction_policy_config = parse_eviction_policy_config();
    let engine = parse_live_policy()?;
    if engine.is_some() {
        // The live policy owns eviction; the watermark loop would remove entries behind its back.
        eviction_policy_config.policy_name = EvictionPolicyName::None;
    }

    let cache_shared_object: CacheSharedObject = Arc::new(Mutex::new(TVCache::new()));
    let eviction_cache = Arc::clone(&cache_shared_object);

    tokio::spawn(async move {
        cache_policy_enforcer::run_eviction_loop(eviction_cache, eviction_policy_config).await;
    });

    info!(address = %listener.local_addr()?, "TVCache listening");

    loop {
        match listener.accept().await {
            Ok((tcp_stream, _ /*this is socket attress but I am nto usin this */)) => {
                let cache_shared_object = Arc::clone(&cache_shared_object);
                let engine = engine.clone();
                let stream = tcp_stream;
                let _ = stream.set_nodelay(true);

                tokio::spawn(async move {
                    let request_handler = RequestHandler::new(cache_shared_object, engine);
                    request_handler.handle_stream(stream).await;
                });
            }
            Err(error) => {
                error!(%error, "failed to accept connection");
            }
        }
    }
}

fn init_tracing() {
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    tracing_subscriber::fmt().with_env_filter(env_filter).init();
}

/// `--cache-policy=lru|lfu|fifo|linear[:WEIGHTS.json]|mlp:MODEL.json` with
/// `--cache-capacity-mib=N` or `-bytes=N` (resident results) and `--snapshot-capacity-mib=N`/`-bytes=N` (external
/// snapshot bytes; default unlimited) runs the policy live on every Find/Insert.
fn parse_live_policy() -> io::Result<Option<Arc<Mutex<live_policy::LiveEngine>>>> {
    use policy::{
        classic::ClassicPolicy, fifo::FifoPolicy, gdsf::{GdsfParams, GdsfPolicy}, linear::*,
        mlp::MlpPolicy, snapshot::SnapshotRule, CachePolicy,
    };
    let mut spec = None;
    let mut capacity_bytes: u64 = 1024 * 1024 * 1024;
    let mut snapshot_bytes: Option<u64> = None;
    let mut combined = false;
    let mut rule = SnapshotRule::All;
    for arg in env::args().skip(1) {
        if arg == "--combined-budget" {
            combined = true;
        } else if let Some(v) = arg.strip_prefix("--snapshot-rule=") {
            rule = SnapshotRule::parse(v).map_err(|e| bad(&e))?;
        }
        if let Some(v) = arg.strip_prefix("--cache-policy=") {
            spec = Some(v.to_string());
        } else if let Some(v) = arg.strip_prefix("--cache-capacity-mib=") {
            capacity_bytes = v.parse::<u64>().map_err(|_| bad("--cache-capacity-mib"))? * 1024 * 1024;
        } else if let Some(v) = arg.strip_prefix("--cache-capacity-bytes=") {
            capacity_bytes = v.parse().map_err(|_| bad("--cache-capacity-bytes"))?;
        } else if let Some(v) = arg.strip_prefix("--snapshot-capacity-mib=") {
            snapshot_bytes = Some(v.parse::<u64>().map_err(|_| bad("--snapshot-capacity-mib"))? * 1024 * 1024);
        } else if let Some(v) = arg.strip_prefix("--snapshot-capacity-bytes=") {
            snapshot_bytes = Some(v.parse().map_err(|_| bad("--snapshot-capacity-bytes"))?);
        }
    }
    let Some(spec) = spec.filter(|s| s != "none") else {
        return Ok(None);
    };
    let (name, file) = match spec.split_once(':') {
        Some((n, f)) => (n.to_string(), Some(f.to_string())),
        None => (spec.clone(), None),
    };
    let open = |f: &Option<String>| -> io::Result<std::io::BufReader<std::fs::File>> {
        let path = f.as_ref().ok_or_else(|| bad("policy file required"))?;
        Ok(std::io::BufReader::new(std::fs::File::open(path)?))
    };
    let policy: Box<dyn CachePolicy> = match name.as_str() {
        "lru" => Box::new(ClassicPolicy::lru()),
        "lfu" => Box::new(ClassicPolicy::lfu()),
        "fifo" => Box::new(FifoPolicy::default()),
        "linear" => {
            let weights: LinearWeights = match &file {
                Some(_) => serde_json::from_reader(open(&file)?).map_err(|e| bad(&e.to_string()))?,
                None => LinearWeights::default(),
            };
            Box::new(LinearPolicy::new(weights).map_err(bad)?)
        }
        "mlp" => Box::new(MlpPolicy::from_json(open(&file)?).map_err(|e| bad(&e))?),
        "gdsf" => {
            let params: GdsfParams = match &file {
                Some(_) => serde_json::from_reader(open(&file)?).map_err(|e| bad(&e.to_string()))?,
                None => GdsfParams::default(),
            };
            Box::new(GdsfPolicy::new(params))
        }
        other => return Err(bad(&format!("unknown --cache-policy {other}"))),
    };
    info!(policy = %name, capacity_bytes, ?snapshot_bytes, combined, rule = rule.name(), "live cache policy enabled");
    Ok(Some(Arc::new(Mutex::new(live_policy::LiveEngine::new(
        policy,
        live_policy::LiveConfig {
            capacity_bytes,
            snapshot_capacity_bytes: snapshot_bytes.unwrap_or(u64::MAX),
            combined,
            snapshot_rule: rule,
        },
    )))))
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid {what}"))
}

fn parse_eviction_policy_config() -> EvictionPolicyConfig {
    let mut eviction_policy = String::from("ttl_and_watermark");
    let mut high_watermark_mb = 1024;
    let mut low_watermark_mb = 768;

    for arg in env::args().skip(1) {
        if let Some(value) = arg.strip_prefix("--eviction-policy=") {
            eviction_policy = value.to_string();
        } else if let Some(value) = arg.strip_prefix("--high-watermark-mb=") {
            high_watermark_mb = value.parse().unwrap_or(high_watermark_mb);
        } else if let Some(value) = arg.strip_prefix("--low-watermark-mb=") {
            low_watermark_mb = value.parse().unwrap_or(low_watermark_mb);
        }
    }

    let policy_name = match eviction_policy.as_str() {
        "none" => EvictionPolicyName::None,
        "ttl_and_watermark" => EvictionPolicyName::TtlAndWatermark,
        _ => EvictionPolicyName::TtlAndWatermark,
    };

    EvictionPolicyConfig::new(policy_name, high_watermark_mb, low_watermark_mb)
}
