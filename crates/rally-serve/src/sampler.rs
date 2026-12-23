use rand::Rng;

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            seed: 42,
            repetition_penalty: 1.08,
        }
    }
}

pub fn apply_repetition_penalty(logits: &mut [f32], generated_ids: &[u32], penalty: f32) {
    if penalty <= 1.0 || generated_ids.is_empty() {
        return;
    }
    for &id in generated_ids {
        if let Some(score) = logits.get_mut(id as usize) {
            if *score > 0.0 {
                *score /= penalty;
            } else {
                *score *= penalty;
            }
        }
    }
}

pub fn sample_next_token<R: Rng + ?Sized>(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut R,
) -> u32 {
    debug_assert!(!logits.is_empty(), "logits cannot be empty");

    if params.temperature <= 1e-6 {
        return argmax(logits);
    }

    let inv_temp = 1.0 / params.temperature;
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(idx, &val)| (idx, ((val - max_logit) * inv_temp).exp()))
        .collect();

    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return argmax(logits);
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    probs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let top_p = params.top_p.clamp(1e-4, 1.0);
    let mut cumulative = 0.0_f32;
    let mut cutoff = 0usize;
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cumulative += p;
        cutoff = idx + 1;
        if cumulative >= top_p {
            break;
        }
    }

    let nucleus = &probs[..cutoff];
    let nucleus_sum: f32 = nucleus.iter().map(|(_, p)| *p).sum();
    let threshold = rng.random::<f32>() * nucleus_sum;

    let mut running = 0.0_f32;
    for &(token_id, p) in nucleus {
        running += p;
        if running >= threshold {
            return token_id as u32;
        }
    }

    nucleus.last().map_or(0, |&(id, _)| id as u32)
}

pub fn token_logprob(logits: &[f32], token_id: u32) -> f32 {
    let Some(&target) = logits.get(token_id as usize) else {
        return f32::NEG_INFINITY;
    };
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&v| (v - max_logit).exp()).sum();
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return f32::NEG_INFINITY;
    }
    target - (max_logit + sum_exp.ln())
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn greedy_picks_maximum_logit() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let logits = [-1.0_f32, 0.2, 3.5, 1.1];
        let token = sample_next_token(&logits, &SamplingParams::default(), &mut rng);
        assert_eq!(token, 2);
    }

    #[test]
    fn top_p_restricts_to_dominant_nucleus() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let logits = [-10.0_f32, 10.0, -10.0, -10.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.9,
            seed: 7,
            repetition_penalty: 1.0,
        };
        for _ in 0..20 {
            assert_eq!(sample_next_token(&logits, &params, &mut rng), 1);
        }
    }

    #[test]
    fn repetition_penalty_dampens_repeated_tokens() {
        let mut logits = [1.0_f32, 4.0, 3.8, -2.0];
        apply_repetition_penalty(&mut logits, &[1], 1.1);
        assert!(
            logits[1] < logits[2],
            "expected penalized token 1 < token 2"
        );
    }

    #[test]
    fn token_logprob_reflects_confidence() {
        let confident = [-10.0_f32, 10.0, -10.0, -10.0];
        let uniform = [0.0_f32, 0.0, 0.0, 0.0];
        assert!(token_logprob(&confident, 1) > -0.01);
        assert!((token_logprob(&uniform, 1) - (0.25_f32).ln()).abs() < 1e-5);
    }
}
