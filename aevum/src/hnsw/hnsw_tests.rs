/// Comprehensive unit tests for the HNSW index.
///
/// Test coverage map (keyed to TASKS.md):
///
/// Task 1.1 — search_layer:       [`search_layer_*`] tests  (marked #[ignore] until impl)
/// Task 1.2 — select_neighbors:   [`select_neighbors_*`] tests (marked #[ignore] until impl)
/// Task 1.3 — insert algorithm:   [`insert_*`] tests
/// Task 1.4 — search / recall:    [`search_*`] + [`recall_*`] tests
/// Task 2.1 — dimension check:    [`dimension_*`] tests        (marked #[ignore] until impl)
/// Task 2.3 — seeded randomness:  [`seed_*`] tests             (marked #[ignore] until impl)
/// Task 2.4 — error handling:     [`error_*`] tests            (marked #[ignore] until impl)
///
/// Tests that can run against the *current* skeleton are active.
/// Tests for features not yet implemented are annotated:
///   `#[ignore = "not yet implemented: <task ref>"]`
///
/// As each task lands, remove the `#[ignore]` line for the relevant tests.

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use crate::{
        distance::{Cosine, Euclidean, InnerProduct},
        hnsw::{builder::HnswConfig, HnswIndex},
        types::{SearchResult, Vector, VectorId},
    };

    // ─────────────────────────────────────────────────────────────────────────
    // Helpers
    // ─────────────────────────────────────────────────────────────────────────

    fn euclidean_index() -> HnswIndex {
        HnswIndex::new(HnswConfig::default(), Box::new(Euclidean))
    }

    fn index_with_m(m: usize, ef: usize) -> HnswIndex {
        HnswIndex::new(HnswConfig::new(m, ef), Box::new(Euclidean))
    }

    /// Generate `n` random-ish vectors of dimension `dim` using a simple LCG
    /// (deterministic, no external deps).
    fn gen_vectors(n: usize, dim: usize, seed: u64) -> Vec<(VectorId, Vector)> {
        let mut state = seed;
        (0..n)
            .map(|i| {
                let v = (0..dim)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        // map to [-1, 1]
                        ((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0
                    })
                    .collect::<Vec<f32>>();
                (i as VectorId, v)
            })
            .collect()
    }

    /// Brute-force top-k by Euclidean distance (ground truth for recall tests).
    fn brute_force_knn(query: &Vector, corpus: &[(VectorId, Vector)], k: usize) -> Vec<VectorId> {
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

    /// Compute recall: |returned ∩ ground_truth| / k
    fn recall(returned: &[SearchResult], ground_truth: &[VectorId]) -> f64 {
        let gt_set: std::collections::HashSet<VectorId> = ground_truth.iter().cloned().collect();
        let hits = returned.iter().filter(|r| gt_set.contains(&r.id)).count();
        hits as f64 / ground_truth.len() as f64
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Task 1.1 — search_layer
    // ─────────────────────────────────────────────────────────────────────────

    /// search_layer on an upper layer (layer > 0) with ef=1 should return
    /// exactly 1 node — the greedy nearest to the query from that layer.
    ///
    /// Required: `HnswIndex::search_layer(query, entry_point, ef, layer) -> Vec<SearchResult>`
    #[test]
    fn search_layer_upper_layer_returns_single_result() {
        let mut index = index_with_m(2, 32);
        let vecs = gen_vectors(50, 4, 1);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        let query = vec![0.1, 0.2, 0.3, 0.4];
        let entry = index.entry_point().unwrap();
        let layer = index
            .all_node_ids()
            .into_iter()
            .filter_map(|id| index.node(id).map(|n| n.max_layer))
            .max()
            .unwrap_or(0);
        if layer == 0 {
            return;
        }
        let results = index.search_layer(&query, entry, 1, layer);
        assert_eq!(results.len(), 1, "upper layer ef=1 must return exactly 1 result");
    }

    /// search_layer on layer 0 with ef=N should return up to ef candidates.
    #[test]
    fn search_layer_bottom_layer_returns_ef_results() {
        let mut index = euclidean_index();
        let vecs = gen_vectors(200, 4, 2);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        let query = vec![0.0, 0.0, 0.0, 0.0];
        let ef = 10;
        let entry = index.entry_point().unwrap();
        let results = index.search_layer(&query, entry, ef, 0);
        assert_eq!(results.len(), ef);
        for w in results.windows(2) {
            assert!(w[0].distance <= w[1].distance);
        }
    }

    /// Candidates returned by search_layer must be ordered by ascending distance.
    #[test]
    fn search_layer_results_are_sorted_ascending() {
        let mut index = euclidean_index();
        let vecs = gen_vectors(120, 8, 3);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        let entry = index.entry_point().unwrap();
        let results = index.search_layer(&vec![0.0; 8], entry, 32, 0);
        for w in results.windows(2) {
            assert!(w[0].distance <= w[1].distance);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Task 1.2 — select_neighbors
    // ─────────────────────────────────────────────────────────────────────────

    /// Simple selection must never return more than M neighbours.
    ///
    /// Required: `select_neighbors_simple(candidates, m) -> Vec<VectorId>`
    #[test]
    fn select_neighbors_simple_never_exceeds_m() {
        let mut index = euclidean_index();
        for i in 0..16u64 {
            index.insert(i, vec![i as f32, 0.0]);
        }
        let candidates = (0..16u64)
            .map(|id| SearchResult::new(id, id as f32))
            .collect::<Vec<_>>();
        let selected = index.select_neighbors_simple_for_test(&candidates, 5);
        assert!(selected.len() <= 5);
    }

    /// Heuristic selection (Algorithm 4) must also never exceed M neighbours.
    #[test]
    fn select_neighbors_heuristic_never_exceeds_m() {
        let mut index = euclidean_index();
        for i in 0..16u64 {
            index.insert(i, vec![i as f32, 0.0]);
        }
        let candidates = (0..16u64)
            .map(|id| SearchResult::new(id, (id as f32) * 0.1))
            .collect::<Vec<_>>();
        let selected = index.select_neighbors_heuristic_for_test(&candidates, 6);
        assert!(selected.len() <= 6);
    }

    /// Heuristic selection should produce more spatially diverse neighbours
    /// than simple selection when candidates span multiple directions.
    #[test]
    fn select_neighbors_heuristic_prefers_diversity() {
        let mut index = euclidean_index();
        let points = vec![
            (1u64, vec![0.20, 0.0]),
            (2, vec![0.22, 0.0]),
            (3, vec![0.24, 0.0]),
            (4, vec![0.26, 0.0]),
            (5, vec![-0.60, 0.0]),
            (6, vec![-0.62, 0.0]),
            (7, vec![-0.64, 0.0]),
            (8, vec![-0.66, 0.0]),
        ];
        for (id, v) in &points {
            index.insert(*id, v.clone());
        }

        let mut candidates = Vec::new();
        for (id, v) in &points {
            candidates.push(SearchResult::new(*id, v[0].abs()));
        }

        let simple = index.select_neighbors_simple_for_test(&candidates, 4);
        let heuristic = index.select_neighbors_heuristic_for_test(&candidates, 4);

        let simple_has_negative = simple.iter().any(|id| *id >= 5);
        let heuristic_has_negative = heuristic.iter().any(|id| *id >= 5);

        assert!(!simple_has_negative, "simple selection should stay near one pole");
        assert!(heuristic_has_negative, "heuristic should include the opposite pole");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Task 1.3 — insert (full algorithm)
    // ─────────────────────────────────────────────────────────────────────────

    // --- Currently passing (skeleton behaviour) ---

    #[test]
    fn insert_empty_index_accepts_first_vector() {
        let mut index = euclidean_index();
        index.insert(1, vec![1.0, 0.0]);
        assert_eq!(index.len(), 1);
        assert!(!index.is_empty());
    }

    #[test]
    fn insert_many_vectors_increments_len() {
        let mut index = euclidean_index();
        for i in 0..100u64 {
            index.insert(i, vec![i as f32, 0.0]);
        }
        assert_eq!(index.len(), 100);
    }

    #[test]
    fn insert_duplicate_id_overwrites_without_growing_len() {
        let mut index = euclidean_index();
        index.insert(1, vec![1.0, 0.0]);
        index.insert(1, vec![2.0, 0.0]); // same id
        assert_eq!(index.len(), 1);
    }

    // --- Require full insert algorithm ---

    /// After inserting 100 vectors the HNSW graph must be connected:
    /// a BFS/DFS from the entry point at layer 0 should reach every node.
    #[test]
    fn insert_100_vectors_graph_is_connected_at_layer_0() {
        let mut index = euclidean_index();
        let vecs = gen_vectors(100, 8, 42);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        assert!(index.is_layer_connected_from_entry(0));
    }

    /// At layer 0 every node must have at most M0 (= 2*M) connections.
    #[test]
    fn insert_100_vectors_layer0_connections_do_not_exceed_m0() {
        let m = 8;
        let mut index = index_with_m(m, 100);
        let vecs = gen_vectors(100, 8, 7);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        for id in index.all_node_ids() {
            let node = index.node(id).unwrap();
            assert!(
                node.connections_at(0).len() <= m * 2,
                "node {} has {} layer-0 connections, limit is {}",
                node.id,
                node.connections_at(0).len(),
                m * 2
            );
        }
    }

    /// At layers > 0 every node must have at most M connections.
    #[test]
    fn insert_100_vectors_upper_layer_connections_do_not_exceed_m() {
        let m = 8;
        let mut index = index_with_m(m, 100);
        let vecs = gen_vectors(100, 8, 13);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        for id in index.all_node_ids() {
            let node = index.node(id).unwrap();
            for layer in 1..=node.max_layer {
                assert!(
                    node.connections_at(layer).len() <= m,
                    "node {} has {} layer-{} connections, limit is {}",
                    node.id,
                    node.connections_at(layer).len(),
                    layer,
                    m
                );
            }
        }
    }

    /// The entry point should be updated to the node with the highest layer.
    #[test]
    fn insert_updates_entry_point_to_highest_layer_node() {
        let mut index = index_with_m(2, 64);
        for (id, v) in gen_vectors(200, 8, 99) {
            index.insert(id, v);
        }
        let entry = index.entry_point().unwrap();
        let entry_layer = index.node(entry).unwrap().max_layer;
        let max_layer = index
            .all_node_ids()
            .into_iter()
            .filter_map(|id| index.node(id).map(|n| n.max_layer))
            .max()
            .unwrap_or(0);
        assert_eq!(entry_layer, max_layer);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Task 1.4 — search (full algorithm)
    // ─────────────────────────────────────────────────────────────────────────

    // --- Currently passing (brute-force fallback) ---

    #[test]
    fn search_empty_index_returns_empty() {
        let index = euclidean_index();
        let results = index.search(&vec![1.0, 2.0], 5);
        assert!(results.is_empty());
    }

    #[test]
    fn search_returns_at_most_k_results() {
        let mut index = euclidean_index();
        for i in 0..10u64 {
            index.insert(i, vec![i as f32]);
        }
        let results = index.search(&vec![5.0], 3);
        assert!(results.len() <= 3);
    }

    #[test]
    fn search_returns_exact_match_first() {
        let mut index = euclidean_index();
        index.insert(1, vec![1.0, 0.0, 0.0]);
        index.insert(2, vec![0.0, 1.0, 0.0]);
        index.insert(3, vec![0.0, 0.0, 1.0]);
        let results = index.search(&vec![1.0, 0.0, 0.0], 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, 1);
        assert!(results[0].distance < 1e-5);
    }

    #[test]
    fn search_results_are_sorted_by_distance_ascending() {
        let mut index = euclidean_index();
        for i in 0..20u64 {
            index.insert(i, vec![i as f32, 0.0]);
        }
        let results = index.search(&vec![10.0, 0.0], 5);
        for w in results.windows(2) {
            assert!(
                w[0].distance <= w[1].distance,
                "results must be sorted ascending: {} > {}",
                w[0].distance,
                w[1].distance
            );
        }
    }

    #[test]
    fn search_k_larger_than_corpus_returns_all() {
        let mut index = euclidean_index();
        index.insert(1, vec![1.0]);
        index.insert(2, vec![2.0]);
        let results = index.search(&vec![1.5], 100);
        assert_eq!(results.len(), 2);
    }

    /// With Cosine distance, identical direction vectors should score ~0 distance.
    #[test]
    fn search_cosine_same_direction_scores_zero() {
        let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Cosine));
        index.insert(1, vec![1.0, 2.0, 3.0]);
        index.insert(2, vec![3.0, 2.0, 1.0]);
        let results = index.search(&vec![1.0, 2.0, 3.0], 1);
        assert_eq!(results[0].id, 1);
        assert!(results[0].distance < 1e-5);
    }

    /// With InnerProduct distance, the most similar vector should rank first.
    #[test]
    fn search_inner_product_most_aligned_ranks_first() {
        let mut index = HnswIndex::new(HnswConfig::default(), Box::new(InnerProduct));
        index.insert(1, vec![0.1, 0.1]);
        index.insert(2, vec![10.0, 10.0]); // strongly aligned with query
        index.insert(3, vec![-5.0, -5.0]); // anti-aligned
        let results = index.search(&vec![1.0, 1.0], 1);
        assert_eq!(results[0].id, 2);
    }

    // --- Recall quality (requires full HNSW search) ---

    /// recall@10 must be >= 0.95 on a 1 000-vector, 128-dim random dataset.
    /// This is the primary correctness criterion from Task 1.4.
    #[test]
    fn recall_at_10_exceeds_095_on_1000_vectors_dim128() {
        let n = 1000;
        let dim = 128;
        let k = 10;
        let n_queries = 50;

        let corpus = gen_vectors(n, dim, 0xDEAD_BEEF);

        let mut index = euclidean_index();
        for (id, v) in &corpus {
            index.insert(*id, v.clone());
        }

        let queries = gen_vectors(n_queries, dim, 0xCAFE_BABE);
        let total_recall: f64 = queries
            .iter()
            .map(|(_, q)| {
                let gt = brute_force_knn(q, &corpus, k);
                let returned = index.search_with_ef(q, k, 400);
                recall(&returned, &gt)
            })
            .sum::<f64>()
            / n_queries as f64;

        assert!(
            total_recall >= 0.95,
            "recall@10 = {:.4} is below the 0.95 threshold",
            total_recall
        );
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Task 1.5 — integration and benchmark
    // ─────────────────────────────────────────────────────────────────────────

    #[test]
    fn end_to_end_insert_search_recall_matches_ground_truth() {
        let n = 300;
        let dim = 32;
        let k = 10;
        let corpus = gen_vectors(n, dim, 123);

        let mut index = euclidean_index();
        for (id, v) in &corpus {
            index.insert(*id, v.clone());
        }

        let queries = gen_vectors(20, dim, 456);
        let avg_recall = queries
            .iter()
            .map(|(_, q)| {
                let gt = brute_force_knn(q, &corpus, k);
                let got = index.search_with_ef(q, k, 256);
                recall(&got, &gt)
            })
            .sum::<f64>()
            / 20.0;
        assert!(avg_recall >= 0.90, "avg recall too low: {:.4}", avg_recall);
    }

    #[test]
    fn search_supports_all_distance_kinds() {
        let vectors = vec![
            (1, vec![1.0, 0.0, 0.0]),
            (2, vec![0.0, 1.0, 0.0]),
            (3, vec![0.0, 0.0, 1.0]),
        ];

        let mut eu = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));
        let mut co = HnswIndex::new(HnswConfig::default(), Box::new(Cosine));
        let mut ip = HnswIndex::new(HnswConfig::default(), Box::new(InnerProduct));
        for (id, v) in &vectors {
            eu.insert(*id, v.clone());
            co.insert(*id, v.clone());
            ip.insert(*id, v.clone());
        }

        let q = vec![1.0, 0.0, 0.0];
        assert_eq!(eu.search(&q, 1)[0].id, 1);
        assert_eq!(co.search(&q, 1)[0].id, 1);
        assert_eq!(ip.search(&q, 1)[0].id, 1);
    }

    #[test]
    #[ignore = "manual benchmark for Task 1.5"]
    fn benchmark_hnsw_vs_bruteforce_n_gt_1000() {
        let n = 2000;
        let dim = 64;
        let k = 10;
        let qn = 100;

        let corpus = gen_vectors(n, dim, 0xAAAA_BBBB);
        let queries = gen_vectors(qn, dim, 0xCCCC_DDDD);
        let mut index = euclidean_index();
        for (id, v) in &corpus {
            index.insert(*id, v.clone());
        }

        let hnsw_start = Instant::now();
        for (_, q) in &queries {
            let _ = index.search_with_ef(q, k, 256);
        }
        let hnsw_cost = hnsw_start.elapsed();

        let brute_start = Instant::now();
        for (_, q) in &queries {
            let _ = brute_force_knn(q, &corpus, k);
        }
        let brute_cost = brute_start.elapsed();

        eprintln!(
            "HNSW: {:?}, brute-force: {:?}, speedup: {:.2}x",
            hnsw_cost,
            brute_cost,
            brute_cost.as_secs_f64() / hnsw_cost.as_secs_f64()
        );
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Task 2.1 — Dimension validation
    // ─────────────────────────────────────────────────────────────────────────

    /// Inserting a vector whose dimension differs from the first should panic
    /// (or return Err once error handling is added — see Task 2.4).
    #[test]
    #[ignore = "not yet implemented: Task 2.1 dimension validation"]
    #[should_panic]
    fn insert_dimension_mismatch_panics() {
        let mut index = euclidean_index();
        index.insert(1, vec![1.0, 2.0, 3.0]); // dim = 3
        index.insert(2, vec![1.0, 2.0]);       // dim = 2 → should panic / Err
    }

    /// Searching with a mismatched query dimension should panic / return Err.
    #[test]
    #[ignore = "not yet implemented: Task 2.1 dimension validation"]
    #[should_panic]
    fn search_dimension_mismatch_panics() {
        let mut index = euclidean_index();
        index.insert(1, vec![1.0, 2.0, 3.0]);
        let _ = index.search(&vec![1.0, 2.0], 1); // wrong dim → panic / Err
    }

    /// `HnswIndex::new_with_dim` should record the declared dimension and
    /// immediately reject mismatched inserts.
    #[test]
    #[ignore = "not yet implemented: Task 2.1 — HnswIndex::new_with_dim"]
    fn new_with_dim_rejects_wrong_dimension_on_first_insert() {
        // let mut index = HnswIndex::new_with_dim(3, HnswConfig::default(), Box::new(Euclidean));
        // assert!(matches!(index.insert(1, vec![1.0, 2.0]), Err(_)));
        todo!("add new_with_dim constructor")
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Task 2.3 — Seeded / reproducible randomness
    // ─────────────────────────────────────────────────────────────────────────

    /// Two indices built with the same seed and same vectors must produce
    /// identical graph structures (same entry point, same layer assignments).
    #[test]
    #[ignore = "not yet implemented: Task 2.3 seeded randomness"]
    fn same_seed_produces_same_graph_structure() {
        // let vecs = gen_vectors(50, 4, 0);
        // let mut idx_a = HnswIndex::new_with_seed(HnswConfig::default(), Box::new(Euclidean), 42);
        // let mut idx_b = HnswIndex::new_with_seed(HnswConfig::default(), Box::new(Euclidean), 42);
        // for (id, v) in &vecs { idx_a.insert(*id, v.clone()); idx_b.insert(*id, v.clone()); }
        // assert_eq!(idx_a.entry_point(), idx_b.entry_point());
        // for id in 0u64..50 {
        //     assert_eq!(idx_a.node(id).max_layer, idx_b.node(id).max_layer);
        // }
        todo!("add seed parameter to HnswIndex::new")
    }

    /// Two indices built with *different* seeds should (with high probability)
    /// differ in at least one node's layer assignment.
    #[test]
    #[ignore = "not yet implemented: Task 2.3 seeded randomness"]
    fn different_seeds_produce_different_graph_structures() {
        todo!("add seed parameter to HnswIndex::new")
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Task 2.4 — Error handling (AevumError + Result return types)
    // ─────────────────────────────────────────────────────────────────────────

    /// insert must return Ok(()) on valid input once Result API is introduced.
    #[test]
    #[ignore = "not yet implemented: Task 2.4 Result return type for insert"]
    fn insert_valid_vector_returns_ok() {
        // let mut index = euclidean_index();
        // assert!(index.insert(1, vec![1.0, 2.0]).is_ok());
        todo!("change insert signature to return Result<(), AevumError>")
    }

    /// insert must return Err(AevumError::DimensionMismatch) on wrong dim.
    #[test]
    #[ignore = "not yet implemented: Task 2.4 AevumError"]
    fn insert_dimension_mismatch_returns_err() {
        // use crate::error::AevumError;
        // let mut index = euclidean_index();
        // index.insert(1, vec![1.0, 2.0]).unwrap();
        // let result = index.insert(2, vec![1.0]);
        // assert!(matches!(result, Err(AevumError::DimensionMismatch { .. })));
        todo!("define AevumError and change insert signature")
    }

    /// search must return Err(AevumError::DimensionMismatch) on wrong query dim.
    #[test]
    #[ignore = "not yet implemented: Task 2.4 AevumError"]
    fn search_dimension_mismatch_returns_err() {
        todo!("define AevumError and change search signature")
    }

    /// Searching a non-existent entry point should return empty, not panic.
    #[test]
    fn search_on_empty_index_does_not_panic() {
        let index = euclidean_index();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            index.search(&vec![0.0, 0.0], 5)
        }));
        assert!(result.is_ok(), "search on empty index must not panic");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Edge cases & stress tests
    // ─────────────────────────────────────────────────────────────────────────

    /// Single vector: search must return it regardless of query.
    #[test]
    fn search_single_vector_always_returns_it() {
        let mut index = euclidean_index();
        index.insert(42, vec![5.0, 5.0, 5.0]);
        let results = index.search(&vec![0.0, 0.0, 0.0], 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, 42);
    }

    /// Inserting two identical vectors should not break search.
    #[test]
    fn insert_identical_vectors_with_different_ids() {
        let mut index = euclidean_index();
        index.insert(1, vec![1.0, 2.0, 3.0]);
        index.insert(2, vec![1.0, 2.0, 3.0]); // exact duplicate data, different id
        assert_eq!(index.len(), 2);
        let results = index.search(&vec![1.0, 2.0, 3.0], 2);
        assert_eq!(results.len(), 2);
        // both should have distance ~0
        assert!(results[0].distance < 1e-5);
        assert!(results[1].distance < 1e-5);
    }

    /// Overwriting a vector should update the search results.
    #[test]
    fn overwrite_vector_updates_search() {
        let mut index = euclidean_index();
        index.insert(1, vec![0.0, 0.0]);
        index.insert(2, vec![10.0, 10.0]);

        // Query near origin — id 1 should be closest
        let r1 = index.search(&vec![0.0, 0.0], 1);
        assert_eq!(r1[0].id, 1);

        // Overwrite id 1 to be far away
        index.insert(1, vec![100.0, 100.0]);
        let r2 = index.search(&vec![0.0, 0.0], 1);
        assert_eq!(r2[0].id, 2, "after overwrite, id 2 should be nearest to origin");
    }

    /// search with k=0 should return empty.
    #[test]
    fn search_k_zero_returns_empty() {
        let mut index = euclidean_index();
        index.insert(1, vec![1.0]);
        let results = index.search(&vec![1.0], 0);
        assert!(results.is_empty());
    }

    /// search_with_ef should return higher recall with higher ef.
    #[test]
    fn higher_ef_search_yields_better_or_equal_recall() {
        let n = 500;
        let dim = 32;
        let k = 10;
        let corpus = gen_vectors(n, dim, 0x1234);
        let mut index = euclidean_index();
        for (id, v) in &corpus {
            index.insert(*id, v.clone());
        }

        let q = &corpus[0].1; // use first corpus vector as query
        let gt = brute_force_knn(q, &corpus, k);

        let r_low = index.search_with_ef(q, k, 16);
        let r_high = index.search_with_ef(q, k, 256);

        let recall_low = recall(&r_low, &gt);
        let recall_high = recall(&r_high, &gt);
        assert!(
            recall_high >= recall_low,
            "higher ef ({recall_high:.3}) should be >= lower ef ({recall_low:.3})"
        );
    }

    /// Graph stays connected after many insert + overwrite cycles.
    #[test]
    fn graph_connected_after_overwrites() {
        let mut index = index_with_m(4, 50);
        let vecs = gen_vectors(80, 4, 0xBEEF);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        // Overwrite half of them
        let overwrites = gen_vectors(40, 4, 0xFACE);
        for (id, v) in &overwrites {
            index.insert(*id, v.clone());
        }
        assert!(
            index.is_layer_connected_from_entry(0),
            "graph must remain connected after overwrites"
        );
    }

    /// All connections at every layer should be bidirectional.
    #[test]
    fn all_connections_are_bidirectional() {
        let mut index = index_with_m(4, 50);
        let vecs = gen_vectors(60, 4, 0xABCD);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        for id in index.all_node_ids() {
            let node = index.node(id).unwrap();
            for layer in 0..=node.max_layer {
                for &neighbor_id in node.connections_at(layer) {
                    let neighbor = index.node(neighbor_id).unwrap();
                    assert!(
                        layer <= neighbor.max_layer
                            && neighbor.connections_at(layer).contains(&id),
                        "edge ({id} -> {neighbor_id}) at layer {layer} is not bidirectional"
                    );
                }
            }
        }
    }

    /// 1-dim vectors — degenerate but should still work.
    #[test]
    fn one_dimensional_vectors() {
        let mut index = euclidean_index();
        for i in 0..50u64 {
            index.insert(i, vec![i as f32]);
        }
        let results = index.search(&vec![25.0], 3);
        assert_eq!(results.len(), 3);
        // nearest should be id 25
        assert_eq!(results[0].id, 25);
    }

    /// High-dimensional vectors (256-dim) with small dataset.
    #[test]
    fn high_dimensional_small_dataset() {
        let n = 30;
        let dim = 256;
        let corpus = gen_vectors(n, dim, 0xF00D);
        let mut index = euclidean_index();
        for (id, v) in &corpus {
            index.insert(*id, v.clone());
        }
        let results = index.search(&corpus[0].1, 5);
        assert_eq!(results.len(), 5);
        // first result must be the query itself
        assert_eq!(results[0].id, 0);
        assert!(results[0].distance < 1e-5);
    }

    /// HnswConfig with small M should still produce a connected graph.
    #[test]
    fn small_m_still_connected() {
        let mut index = index_with_m(2, 32);
        let vecs = gen_vectors(50, 8, 0xD00D);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        assert!(
            index.is_layer_connected_from_entry(0),
            "even M=2 should produce a connected graph"
        );
    }

    /// ef_construction = 1 is extreme but must not crash.
    #[test]
    fn ef_construction_one_does_not_crash() {
        let mut index = HnswIndex::new(HnswConfig::new(4, 1), Box::new(Euclidean));
        let vecs = gen_vectors(30, 4, 0xBAAD);
        for (id, v) in &vecs {
            index.insert(*id, v.clone());
        }
        let results = index.search(&vec![0.0; 4], 5);
        assert!(!results.is_empty());
    }
}
