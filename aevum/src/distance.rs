use crate::types::Vector;

pub trait DistanceMetric: Send + Sync {
    fn distance(&self, a: &Vector, b: &Vector) -> f32;
}

pub struct Euclidean;
pub struct Cosine;
pub struct InnerProduct;

impl DistanceMetric for Euclidean {
    fn distance(&self, a: &Vector, b: &Vector) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    }
}

impl DistanceMetric for Cosine {
    fn distance(&self, a: &Vector, b: &Vector) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x.powi(2)).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x.powi(2)).sum::<f32>().sqrt();
        let denom = norm_a * norm_b;
        if denom == 0.0 {
            1.0
        } else {
            1.0 - (dot / denom)
        }
    }
}

impl DistanceMetric for InnerProduct {
    fn distance(&self, a: &Vector, b: &Vector) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        -dot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_euclidean_same_vector() {
        let v = vec![1.0, 2.0, 3.0];
        assert_eq!(Euclidean.distance(&v, &v), 0.0);
    }

    #[test]
    fn test_euclidean_known_distance() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        assert!((Euclidean.distance(&a, &b) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_same_direction() {
        let v = vec![1.0, 2.0, 3.0];
        assert!(Cosine.distance(&v, &v).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        assert!((Cosine.distance(&a, &b) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_inner_product() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        // dot = 4+10+18 = 32, distance = -32
        assert!((InnerProduct.distance(&a, &b) - (-32.0)).abs() < 1e-6);
    }
}
