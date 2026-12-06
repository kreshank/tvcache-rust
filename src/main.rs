use std::sync::Arc;
use std::{env, io};

use tokio::{net::TcpListener, sync::Mutex};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use tvcache::{
    cache_policy_enforcer,
    eviction::{EvictionPolicyConfig, EvictionPolicyName},
    live_policy::{self, LiveEngine},
    request_handler::RequestHandler,
    tvcache::TVCache,
    types::CacheSharedObject,
};

#[tokio::main]
async fn main() -> io::Result<()> {
    init_tracing();

    let (eviction_policy_config, engine) =
        parse_eviction_policy_config().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let bind = env::var("TVCACHE_BIND").unwrap_or_else(|_| "0.0.0.0:7878".into());
    let listener = TcpListener::bind(&bind).await?;

    let cache_shared_object: CacheSharedObject = Arc::new(Mutex::new(TVCache::new()));
    let eviction_cache = Arc::clone(&cache_shared_object);
    let eviction_engine = engine.clone();

    tokio::spawn(async move {
        cache_policy_enforcer::run_eviction_loop(eviction_cache, eviction_policy_config, eviction_engine)
            .await;
    });

    info!(address = %listener.local_addr()?, "TVCache listening");

    loop {
        match listener.accept().await {
            Ok((tcp_stream, _ /*this is socket attress but I am nto usin this */)) => {
                let cache_shared_object = Arc::clone(&cache_shared_object);
                let engine = engine.clone();
                let stream = tcp_stream;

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

/// `--eviction-policy=lru|lfu|fifo|linear|mlp` runs that CachePolicy under a
/// `--high-watermark-mb` byte budget (policy mode); `none` and `ttl_and_watermark`
/// keep the original background enforcer.
fn parse_eviction_policy_config() -> Result<(EvictionPolicyConfig, Option<LiveEngine>), String> {
    let mut eviction_policy = String::from("ttl_and_watermark");
    let mut high_watermark_mb: u32 = 1024;
    let mut low_watermark_mb = 768;
    let mut policy_file = None;
    let mut admission = None;

    for arg in env::args().skip(1) {
        if let Some(value) = arg.strip_prefix("--eviction-policy=") {
            eviction_policy = value.to_string();
        } else if let Some(value) = arg.strip_prefix("--high-watermark-mb=") {
            high_watermark_mb = value.parse().unwrap_or(high_watermark_mb);
        } else if let Some(value) = arg.strip_prefix("--low-watermark-mb=") {
            low_watermark_mb = value.parse().unwrap_or(low_watermark_mb);
        } else if let Some(value) = arg.strip_prefix("--policy-file=") {
            policy_file = Some(value.to_string());
        } else if let Some(value) = arg.strip_prefix("--admission=") {
            admission = Some(value.to_string());
        }
    }

    let policy_name = match eviction_policy.as_str() {
        "none" => EvictionPolicyName::None,
        "ttl_and_watermark" => EvictionPolicyName::TtlAndWatermark,
        name => {
            let capacity = high_watermark_mb as u64 * 1024 * 1024;
            let engine = live_policy::build(name, policy_file.as_deref(), admission.as_deref(), capacity)
                .map_err(|e| format!("--eviction-policy={name}: {e}"))?;
            info!(policy = name, capacity_bytes = capacity, admission = ?admission, "live cache policy");
            let config = EvictionPolicyConfig::new(EvictionPolicyName::None, high_watermark_mb, low_watermark_mb);
            return Ok((config, Some(Arc::new(Mutex::new(engine)))));
        }
    };
    if policy_file.is_some() || admission.is_some() {
        return Err(format!(
            "--policy-file and --admission need a policy (lru|lfu|fifo|linear|mlp), not {eviction_policy}"
        ));
    }

    Ok((EvictionPolicyConfig::new(policy_name, high_watermark_mb, low_watermark_mb), None))
}
