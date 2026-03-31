pub type VectorId = u64;

pub type Vector = Vec<f32>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceKind {
    Euclidean,
    Cosine,
    InnerProduct,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: VectorId,
    pub distance: f32,
}

impl SearchResult {
    pub fn new(id: VectorId, distance: f32) -> Self {
        Self { id, distance }
    }
}

#[derive(Debug, Clone)]
pub struct VectorRecord {
    pub id: VectorId,
    pub vector: Vector,
}
