//! Reusable policy contracts and trace adapters for experiments.
pub mod candidates;
pub mod engine;
pub mod policy;
pub mod replay;
// Share server components with controlled replay experiments.
pub mod cache_policy_enforcer;
pub mod eviction;
pub mod live_policy;
pub mod protocol_primitives;
pub mod request_handler;
pub mod tcg;
pub mod tvcache;
pub mod types;
pub mod utils;
