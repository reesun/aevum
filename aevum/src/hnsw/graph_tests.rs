/// Unit tests for graph::Node
/// Covers Task 1.3 (connection management) and Task 1.2 (neighbor bookkeeping).
#[cfg(test)]
mod tests {
    use super::super::Node;

    // ── Construction ──────────────────────────────────────────────────────────

    #[test]
    fn node_new_has_correct_layer_count() {
        let node = Node::new(42, 3);
        assert_eq!(node.max_layer, 3);
        // layers 0..=3 => 4 connection slots
        assert_eq!(node.connections.len(), 4);
    }

    #[test]
    fn node_new_layer_zero_has_empty_connections() {
        let node = Node::new(1, 0);
        assert_eq!(node.connections_at(0).len(), 0);
    }

    #[test]
    fn node_connections_at_returns_empty_initially() {
        let node = Node::new(7, 5);
        for layer in 0..=5 {
            assert!(
                node.connections_at(layer).is_empty(),
                "layer {layer} should start empty"
            );
        }
    }

    // ── Mutation helpers (will be exercised by insert algorithm) ─────────────

    #[test]
    fn node_connections_can_be_pushed() {
        let mut node = Node::new(10, 2);
        node.connections[0].push(1);
        node.connections[0].push(2);
        node.connections[1].push(3);

        assert_eq!(node.connections_at(0), &[1u64, 2u64]);
        assert_eq!(node.connections_at(1), &[3u64]);
        assert!(node.connections_at(2).is_empty());
    }

    #[test]
    fn node_id_is_preserved() {
        let node = Node::new(999, 0);
        assert_eq!(node.id, 999);
    }
}
