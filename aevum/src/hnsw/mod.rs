pub mod builder;
pub mod graph;
#[cfg(test)]
mod hnsw_tests;

use crate::distance::DistanceMetric;
use crate::storage::{MemoryStorage, VectorStorage};
use crate::types::{SearchResult, Vector, VectorId};

use builder::HnswConfig;
use graph::Node;

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
struct Candidate {
    id: VectorId,
    distance: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.distance.total_cmp(&other.distance) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.id.cmp(&other.id))
    }
}

pub struct HnswIndex {
    config: HnswConfig,
    storage: MemoryStorage,
    nodes: HashMap<VectorId, Node>,
    entry_point: Option<VectorId>,
    max_level: usize,
    distance: Box<dyn DistanceMetric>,
}

impl HnswIndex {
    pub fn new(config: HnswConfig, distance: Box<dyn DistanceMetric>) -> Self {
        Self {
            config,
            storage: MemoryStorage::new(),
            nodes: HashMap::new(),
            entry_point: None,
            max_level: 0,
            distance,
        }
    }

    pub fn insert(&mut self, id: VectorId, vector: Vector) {
        self.detach_existing_node(id);

        let level = self.random_level();
        let node = Node::new(id, level);
        self.storage.insert(id, vector);
        self.nodes.insert(id, node);

        if self.entry_point.is_none() {
            self.entry_point = Some(id);
            self.max_level = level;
            return;
        }

        let mut entry_point = self.entry_point.expect("entry_point checked above");
        let Some(query) = self.storage.get(id).cloned() else {
            return;
        };
        let previous_max_level = self.max_level;

        if previous_max_level > level {
            for current_layer in ((level + 1)..=previous_max_level).rev() {
                let found = self.search_layer(&query, entry_point, 1, current_layer);
                if let Some(best) = found.first() {
                    entry_point = best.id;
                }
            }
        }

        let connect_top_layer = std::cmp::min(level, previous_max_level);
        for current_layer in (0..=connect_top_layer).rev() {
            let candidates = self.search_layer(
                &query,
                entry_point,
                self.config.ef_construction.max(1),
                current_layer,
            );
            let selected = self.select_neighbor_ids(&candidates, self.m_for_layer(current_layer));
            for neighbor_id in selected {
                self.connect_bidirectional(id, neighbor_id, current_layer);
            }
            if let Some(best) = candidates.first() {
                entry_point = best.id;
            }
        }

        if level > self.max_level {
            self.entry_point = Some(id);
            self.max_level = level;
        } else if let Some(current_entry) = self.entry_point {
            if !self.nodes.contains_key(&current_entry) {
                self.entry_point = Some(id);
            }
        }
    }

    pub fn search(&self, query: &Vector, k: usize) -> Vec<SearchResult> {
        self.search_with_ef(query, k, self.config.ef_search)
    }

    pub fn search_with_ef(&self, query: &Vector, k: usize, ef_search: usize) -> Vec<SearchResult> {
        if self.entry_point.is_none() || k == 0 {
            return Vec::new();
        }

        let mut entry_point = self.entry_point.expect("entry_point checked above");
        for current_layer in (1..=self.max_level).rev() {
            let found = self.search_layer(query, entry_point, 1, current_layer);
            if let Some(best) = found.first() {
                entry_point = best.id;
            }
        }

        let ef = ef_search.max(k).max(1);
        let mut results = self.search_layer(query, entry_point, ef, 0);
        results.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
        results.truncate(k);
        results
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn random_level(&self) -> usize {
        let r: f64 = rand_f64();
        (-r.ln() * self.config.level_multiplier) as usize
    }

    #[cfg(test)]
    pub(crate) fn entry_point(&self) -> Option<VectorId> {
        self.entry_point
    }

    #[cfg(test)]
    pub(crate) fn node(&self, id: VectorId) -> Option<&Node> {
        self.nodes.get(&id)
    }

    pub(crate) fn search_layer(
        &self,
        query: &Vector,
        entry_point: VectorId,
        ef: usize,
        layer: usize,
    ) -> Vec<SearchResult> {
        if ef == 0 || !self.nodes.contains_key(&entry_point) {
            return Vec::new();
        }

        let Some(entry_dist) = self.distance_to_id(query, entry_point) else {
            return Vec::new();
        };

        let mut visited = HashSet::new();
        let mut candidates: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();
        let mut results: BinaryHeap<Candidate> = BinaryHeap::new();

        visited.insert(entry_point);
        candidates.push(Reverse(Candidate {
            id: entry_point,
            distance: entry_dist,
        }));
        results.push(Candidate {
            id: entry_point,
            distance: entry_dist,
        });

        while let Some(Reverse(current)) = candidates.pop() {
            let worst_dist = results
                .peek()
                .map(|c| c.distance)
                .unwrap_or(f32::INFINITY);
            if current.distance > worst_dist {
                break;
            }

            for neighbor_id in self.neighbors_at(current.id, layer) {
                if !visited.insert(neighbor_id) {
                    continue;
                }

                let Some(distance) = self.distance_to_id(query, neighbor_id) else {
                    continue;
                };

                let should_add = results.len() < ef
                    || distance
                        < results
                            .peek()
                            .map(|c| c.distance)
                            .unwrap_or(f32::INFINITY);

                if should_add {
                    let candidate = Candidate {
                        id: neighbor_id,
                        distance,
                    };
                    candidates.push(Reverse(candidate));
                    results.push(candidate);
                    if results.len() > ef {
                        let _ = results.pop();
                    }
                }
            }
        }

        let mut out: Vec<SearchResult> = results
            .into_iter()
            .map(|c| SearchResult::new(c.id, c.distance))
            .collect();
        out.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
        out
    }

    fn neighbors_at(&self, node_id: VectorId, layer: usize) -> Vec<VectorId> {
        self.nodes
            .get(&node_id)
            .and_then(|n| n.connections.get(layer).cloned())
            .unwrap_or_default()
    }

    fn sanitize_distance(distance: f32) -> f32 {
        if distance.is_nan() {
            f32::INFINITY
        } else {
            distance
        }
    }

    fn distance_to_id(&self, query: &Vector, id: VectorId) -> Option<f32> {
        self.storage
            .get(id)
            .map(|v| Self::sanitize_distance(self.distance.distance(query, v)))
    }

    fn distance_between_ids(&self, a: VectorId, b: VectorId) -> Option<f32> {
        let va = self.storage.get(a)?;
        let vb = self.storage.get(b)?;
        Some(Self::sanitize_distance(self.distance.distance(va, vb)))
    }

    fn select_neighbors_simple(&self, candidates: &[SearchResult], m: usize) -> Vec<VectorId> {
        let mut sorted = candidates.to_vec();
        sorted.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
        sorted.into_iter().take(m).map(|c| c.id).collect()
    }

    fn select_neighbors_heuristic(
        &self,
        candidates: &[SearchResult],
        m: usize,
    ) -> Vec<VectorId> {
        let mut sorted = candidates.to_vec();
        sorted.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));

        let mut selected: Vec<VectorId> = Vec::new();
        for candidate in &sorted {
            if selected.len() >= m {
                break;
            }

            let mut good = true;
            for &chosen in &selected {
                let Some(d_chosen) = self.distance_between_ids(candidate.id, chosen) else {
                    continue;
                };
                if d_chosen < candidate.distance {
                    good = false;
                    break;
                }
            }

            if good {
                selected.push(candidate.id);
            }
        }

        if selected.len() < m {
            for candidate in sorted {
                if selected.len() >= m {
                    break;
                }
                if !selected.contains(&candidate.id) {
                    selected.push(candidate.id);
                }
            }
        }

        selected
    }

    fn select_neighbor_ids(&self, candidates: &[SearchResult], m: usize) -> Vec<VectorId> {
        if self.config.use_heuristic {
            self.select_neighbors_heuristic(candidates, m)
        } else {
            self.select_neighbors_simple(candidates, m)
        }
    }

    #[cfg(test)]
    pub(crate) fn select_neighbors_simple_for_test(
        &self,
        candidates: &[SearchResult],
        m: usize,
    ) -> Vec<VectorId> {
        self.select_neighbors_simple(candidates, m)
    }

    #[cfg(test)]
    pub(crate) fn select_neighbors_heuristic_for_test(
        &self,
        candidates: &[SearchResult],
        m: usize,
    ) -> Vec<VectorId> {
        self.select_neighbors_heuristic(candidates, m)
    }

    fn add_connection_one_way(&mut self, from: VectorId, to: VectorId, layer: usize) {
        let Some(node) = self.nodes.get_mut(&from) else {
            return;
        };
        if layer > node.max_layer {
            return;
        }
        let links = &mut node.connections[layer];
        if !links.contains(&to) {
            links.push(to);
        }
    }

    fn m_for_layer(&self, layer: usize) -> usize {
        if layer == 0 {
            self.config.m0
        } else {
            self.config.m
        }
    }

    fn prune_connections(&mut self, node_id: VectorId, layer: usize) {
        let m = self.m_for_layer(layer);
        let Some(query) = self.storage.get(node_id).cloned() else {
            return;
        };
        let neighbors = self.neighbors_at(node_id, layer);
        if neighbors.len() <= m {
            return;
        }

        let mut candidates = Vec::new();
        for &neighbor_id in &neighbors {
            if let Some(distance) = self.distance_to_id(&query, neighbor_id) {
                candidates.push(SearchResult::new(neighbor_id, distance));
            }
        }

        let selected = self.select_neighbor_ids(&candidates, m);
        if let Some(node) = self.nodes.get_mut(&node_id) {
            node.connections[layer] = selected;
        }
    }

    fn connect_bidirectional(&mut self, a: VectorId, b: VectorId, layer: usize) {
        self.add_connection_one_way(a, b, layer);
        self.add_connection_one_way(b, a, layer);
        self.prune_connections(a, layer);
        self.prune_connections(b, layer);
    }

    fn detach_existing_node(&mut self, id: VectorId) {
        let Some(old_node) = self.nodes.get(&id).cloned() else {
            return;
        };
        for (layer, neighbors) in old_node.connections.iter().enumerate() {
            for &neighbor_id in neighbors {
                if let Some(neighbor) = self.nodes.get_mut(&neighbor_id) {
                    if layer <= neighbor.max_layer {
                        neighbor.connections[layer].retain(|&x| x != id);
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_layer_connected_from_entry(&self, layer: usize) -> bool {
        let Some(entry) = self.entry_point else {
            return true;
        };
        let mut stack = vec![entry];
        let mut visited = HashSet::new();

        while let Some(node_id) = stack.pop() {
            if !visited.insert(node_id) {
                continue;
            }
            for neighbor in self.neighbors_at(node_id, layer) {
                if !visited.contains(&neighbor) {
                    stack.push(neighbor);
                }
            }
        }

        let expected = self
            .nodes
            .values()
            .filter(|node| layer <= node.max_layer)
            .count();
        visited.len() == expected
    }

    #[cfg(test)]
    pub(crate) fn all_node_ids(&self) -> Vec<VectorId> {
        self.nodes.keys().copied().collect()
    }
}

fn rand_f64() -> f64 {
    use std::cell::Cell;
    thread_local! {
        static STATE: Cell<u64> = Cell::new(0x12345678_9abcdef0);
    }
    STATE.with(|s| {
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        let unit = (x as f64) / (u64::MAX as f64);
        unit.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::Euclidean;

    #[test]
    fn test_hnsw_new_and_empty() {
        let index = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));
        assert!(index.is_empty());
        assert_eq!(index.len(), 0);
    }

    #[test]
    fn test_hnsw_insert_and_search() {
        let mut index = HnswIndex::new(HnswConfig::default(), Box::new(Euclidean));
        index.insert(1, vec![1.0, 0.0, 0.0]);
        index.insert(2, vec![0.0, 1.0, 0.0]);
        index.insert(3, vec![0.0, 0.0, 1.0]);

        assert_eq!(index.len(), 3);

        let results = index.search(&vec![1.0, 0.0, 0.0], 2);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, 1);
        assert!(results[0].distance < 1e-6);
    }
}
