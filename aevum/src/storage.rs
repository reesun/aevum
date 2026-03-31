use std::collections::HashMap;

use crate::types::{Vector, VectorId};

pub trait VectorStorage: Send + Sync {
    fn insert(&mut self, id: VectorId, vector: Vector);
    fn get(&self, id: VectorId) -> Option<&Vector>;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct MemoryStorage {
    vectors: HashMap<VectorId, Vector>,
}

impl MemoryStorage {
    pub fn new() -> Self {
        Self {
            vectors: HashMap::new(),
        }
    }
}

impl Default for MemoryStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl VectorStorage for MemoryStorage {
    fn insert(&mut self, id: VectorId, vector: Vector) {
        self.vectors.insert(id, vector);
    }

    fn get(&self, id: VectorId) -> Option<&Vector> {
        self.vectors.get(&id)
    }

    fn len(&self) -> usize {
        self.vectors.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_storage_insert_and_get() {
        let mut storage = MemoryStorage::new();
        storage.insert(1, vec![1.0, 2.0, 3.0]);
        assert_eq!(storage.get(1), Some(&vec![1.0, 2.0, 3.0]));
        assert_eq!(storage.get(2), None);
    }

    #[test]
    fn test_memory_storage_len() {
        let mut storage = MemoryStorage::new();
        assert!(storage.is_empty());
        storage.insert(1, vec![1.0]);
        storage.insert(2, vec![2.0]);
        assert_eq!(storage.len(), 2);
    }
}
