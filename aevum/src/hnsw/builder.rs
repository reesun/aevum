#[derive(Debug, Clone)]
pub struct HnswConfig {
    /// Maximum number of connections per node per layer.
    pub m: usize,
    /// Maximum number of connections for layer 0.
    pub m0: usize,
    /// Size of the dynamic candidate list during construction.
    pub ef_construction: usize,
    /// Candidate size during layer-0 search.
    pub ef_search: usize,
    /// Whether to use the heuristic neighbor selection strategy.
    pub use_heuristic: bool,
    /// Normalization factor for level generation: 1 / ln(M).
    pub level_multiplier: f64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        let m = 16;
        Self {
            m,
            m0: m * 2,
            ef_construction: 200,
            ef_search: 200,
            use_heuristic: true,
            level_multiplier: 1.0 / (m as f64).ln(),
        }
    }
}

impl HnswConfig {
    pub fn new(m: usize, ef_construction: usize) -> Self {
        Self {
            m,
            m0: m * 2,
            ef_construction,
            ef_search: ef_construction,
            use_heuristic: true,
            level_multiplier: 1.0 / (m as f64).ln(),
        }
    }
}
