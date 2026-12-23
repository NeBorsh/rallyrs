use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct CosineSchedule {
    pub max_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineSchedule {
    pub fn lr_at(&self, step: usize) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.max_lr * ((step + 1) as f64 / self.warmup_steps as f64);
        }

        if step >= self.total_steps || self.total_steps <= self.warmup_steps {
            return self.min_lr;
        }

        let decay_steps = (self.total_steps - self.warmup_steps) as f64;
        let progress = (step - self.warmup_steps) as f64 / decay_steps;
        let cosine = 0.5 * (1.0 + (PI * progress).cos());

        self.min_lr + cosine * (self.max_lr - self.min_lr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warmup_peaks_at_max_lr_and_decays_smoothly_to_min_lr() {
        let sched = CosineSchedule {
            max_lr: 3e-4,
            min_lr: 3e-5,
            warmup_steps: 100,
            total_steps: 1_000,
        };

        assert!((sched.lr_at(0) - 3e-6).abs() < 1e-12);
        assert!((sched.lr_at(99) - 3e-4).abs() < 1e-12);
        let mid = sched.lr_at(550);
        let expected_mid = 0.5 * (sched.max_lr + sched.min_lr);
        assert!((mid - expected_mid).abs() < 1e-6);
        assert!((sched.lr_at(1_000) - 3e-5).abs() < 1e-12);
    }
}
