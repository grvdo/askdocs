//! Fusión RRF y puntuación híbrida para el buscador de askdocs.

pub struct Hit {
    pub chunk_id: usize,
    pub score: f32,
}

/// Fusiona múltiples listas de ranking con Reciprocal Rank Fusion.
/// `k = 60` amortigua el peso de los primeros puestos.
pub fn rrf_fuse(rankings: &[Vec<usize>], k: usize) -> Vec<(usize, f32)> {
    let mut fused: std::collections::HashMap<usize, f32> = std::collections::HashMap::new();
    for ranking in rankings {
        for (pos, chunk_id) in ranking.iter().enumerate() {
            *fused.entry(*chunk_id).or_insert(0.0) += 1.0 / (k as f32 + (pos + 1) as f32);
        }
    }
    let mut out: Vec<(usize, f32)> = fused.into_iter().collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    out
}
