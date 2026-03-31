//! Cross-crate integration tests for the `aevum` library.
//!
//! These tests exercise the **public API only** — they import from `aevum`
//! exactly the way a downstream consumer would. Covers:
//!
//!  - Task 1.5: end-to-end insert → search → recall verification
//!  - Task 1.5: all three DistanceKind metrics
//!  - Public API surface checks (constructors, type re-exports)
//!  - Edge cases visible through the public API

use aevum::{
    Cosine, Euclidean, HnswConfig, HnswIndex, InnerProduct,
    SearchResult, Vector, VectorId,
};

// ── Helpers ─────────────────────────────────────────────────────────────────

fn gen_vectors(n: usize, dim: usize, seed: u64) -> Vec<(VectorId, Vector)> {
    let mut state = seed;
    (0..n)
        .map(|i| {
            let v = (0..dim)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0
                })
                .collect::<Vec<f32>>();
            (i as VectorId, v)
        })
        .collect()
}

fn brute_force_knn_euclidean(
    query: &Vector,
    corpus: &[(VectorId, Vector)],
    k: usize,
) -> Vec<VectorId> {
    let mut dists: Vec<(VectorId, f32)> = corpus
        .iter()
        .map(|(id, v)| {
            let d = v
                .iter()
                .zip(query.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt();
            (*id, d)
        })
        .collect();
    dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    dists.truncate(k);
    dists.into_iter().map(|(id, _)| id).collect()
}

fn recall(returned: &[SearchResult], ground_truth: &[VectorId]) -> f64 {
    let gt: std::collections::HashSet<VectorId> = ground_truth.iter().cloned().collect();
    let hits = returned.iter().filter(|r| gt.contains(&r.id)).count();
    hits as f64 / ground_truth.len() as f64
}

// ── End-to-end recall (Task 1.5) ────────────────────────────────────────────

#[test]
fn e2e_euclidean_recall_at_10() {
    let n = 500;
    let dim = 64;
    let k = 10;
    let n_queries = 30;

    let corpus = gen_vectors(n, dim, 0x1111);
    let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));
    for (id, v) in &corpus {
        index.insert(*id, v.clone());
    }

    let queries = gen_vectors(n_queries, dim, 0x2222);
    let avg: f64 = queries
        .iter()
        .map(|(_, q)| {
            let gt = brute_force_knn_euclidean(q, &corpus, k);
            let got = index.search(q, k);
            recall(&got, &gt)
        })
        .sum::<f64>()
        / n_queries as f64;

    assert!(avg >= 0.90, "Euclidean recall@10 = {avg:.4}, expected >= 0.90");
}

#[test]
fn e2e_cosine_nearest_match() {
    let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Cosine));
    // Normalized-ish vectors pointing in different directions
    index.insert(1, vec![1.0, 0.0, 0.0]);
    index.insert(2, vec![0.0, 1.0, 0.0]);
    index.insert(3, vec![0.0, 0.0, 1.0]);
    index.insert(4, vec![0.707, 0.707, 0.0]);

    let results = index.search(&vec![1.0, 0.0, 0.0], 1);
    assert_eq!(results[0].id, 1);

    // query most aligned with vec 4
    let results2 = index.search(&vec![0.5, 0.5, 0.0], 1);
    assert_eq!(results2[0].id, 4);
}

#[test]
fn e2e_inner_product_nearest_match() {
    let mut index = HnswIndex::new(HnswConfig::default(), Box::new(InnerProduct));
    index.insert(1, vec![1.0, 0.0]);
    index.insert(2, vec![0.0, 1.0]);
    index.insert(3, vec![10.0, 10.0]); // highest dot product with [1,1]

    let results = index.search(&vec![1.0, 1.0], 1);
    assert_eq!(results[0].id, 3);
}

// ── Public API surface checks ───────────────────────────────────────────────

#[test]
fn hnsw_config_default_has_sane_values() {
    let cfg = HnswConfig::default();
    assert!(cfg.m >= 2, "m should be at least 2");
    assert!(cfg.m0 >= cfg.m, "m0 should be >= m");
    assert!(cfg.ef_construction >= cfg.m, "ef_construction should be >= m");
}

#[test]
fn hnsw_config_new_respects_m_and_ef() {
    let cfg = HnswConfig::new(8, 64);
    assert_eq!(cfg.m, 8);
    assert_eq!(cfg.m0, 16);
    assert_eq!(cfg.ef_construction, 64);
}

#[test]
fn empty_index_reports_correct_state() {
    let index = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));
    assert!(index.is_empty());
    assert_eq!(index.len(), 0);
    assert!(index.search(&vec![0.0], 10).is_empty());
}

#[test]
fn insert_and_len_are_consistent() {
    let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));
    for i in 1..=50u64 {
        index.insert(i, vec![i as f32; 4]);
        assert_eq!(index.len(), i as usize);
    }
}

// ── Correctness edge cases ──────────────────────────────────────────────────

/// Search among perfectly collinear points should rank correctly.
#[test]
fn collinear_points_ranked_by_distance() {
    let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));
    for i in 0..20u64 {
        index.insert(i, vec![i as f32 * 10.0, 0.0]);
    }
    let results = index.search(&vec![50.0, 0.0], 5);
    assert_eq!(results[0].id, 5); // 50.0 / 10.0 = 5
}

/// All vectors identical — search should return k of them (no crash from
/// zero-distance ties).
#[test]
fn all_identical_vectors() {
    let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));
    for i in 0..10u64 {
        index.insert(i, vec![1.0, 1.0, 1.0]);
    }
    let results = index.search(&vec![1.0, 1.0, 1.0], 5);
    assert_eq!(results.len(), 5);
    // All distances should be 0
    for r in &results {
        assert!(r.distance < 1e-5);
    }
}

/// Insert vectors, search, then insert more — incremental build.
#[test]
fn incremental_insert_then_search() {
    let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));

    // Phase 1: insert 50 vectors
    let batch1 = gen_vectors(50, 8, 0xAAAA);
    for (id, v) in &batch1 {
        index.insert(*id, v.clone());
    }
    assert_eq!(index.len(), 50);
    let r1 = index.search(&batch1[0].1, 5);
    assert_eq!(r1[0].id, 0); // should find itself

    // Phase 2: insert 50 more
    let batch2: Vec<(VectorId, Vector)> = gen_vectors(50, 8, 0xBBBB)
        .into_iter()
        .map(|(id, v)| (id + 50, v))
        .collect();
    for (id, v) in &batch2 {
        index.insert(*id, v.clone());
    }
    assert_eq!(index.len(), 100);

    // search should span both batches
    let results = index.search(&batch2[0].1, 10);
    assert_eq!(results.len(), 10);
    assert_eq!(results[0].id, 50); // batch2[0] has id=50
}

/// Zero vector should not cause division by zero in Cosine distance.
#[test]
fn cosine_distance_with_zero_vector_does_not_panic() {
    let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Cosine));
    index.insert(1, vec![0.0, 0.0, 0.0]); // zero vector
    index.insert(2, vec![1.0, 0.0, 0.0]);
    // searching with zero vector — cosine is undefined but should not panic
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        index.search(&vec![0.0, 0.0, 0.0], 2)
    }));
    assert!(result.is_ok(), "cosine search with zero vector must not panic");
}
