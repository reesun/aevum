use crate::types::VectorId;

#[cfg(test)]
#[path = "graph_tests.rs"]
mod graph_tests;

#[derive(Debug, Clone)]
pub struct Node {
    pub id: VectorId,
    /// Connections per layer. `connections[i]` holds neighbor IDs at layer `i`.
    pub connections: Vec<Vec<VectorId>>,
    pub max_layer: usize,
}

impl Node {
    pub fn new(id: VectorId, max_layer: usize) -> Self {
        let connections = vec![Vec::new(); max_layer + 1];
        Self {
            id,
            connections,
            max_layer,
        }
    }

    pub fn connections_at(&self, layer: usize) -> &[VectorId] {
        &self.connections[layer]
    }
}
