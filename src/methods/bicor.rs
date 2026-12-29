//! Biweight midcorrelation (Wilcox 2012, ch. 9; Langfelder & Horvath 2012,
//! J. Stat. Softw. 46(11)). Written from the published definition.
//!
//! For a row x with median `med` and raw MAD `mad` (no 1.4826 factor):
//! u_k = (x_k − med) / (9·mad), w_k = (1 − u_k²)² for |u_k| < 1 else 0,
//! a_k = (x_k − med)·w_k, z = a / ‖a‖. bicor(x, y) = Σ z^x_k z^y_k.
//!
//! `max_p_outliers = p < 1`: on each side of the median separately, the
//! weight-function scale is widened from 9·mad to twice the distance between
//! the median and the type-7 quantile at p (below) or 1 − p (above), when
//! that is larger. The behaviour follows the WGCNA documentation of
//! `maxPOutliers`; the exact scaling (factor 2) was determined by black-box
//! comparison with `WGCNA::bicor` output and reproduces it to ≤ 3.3e-16 on
//! every fixture (see docs/parity.md).

use crate::engine::RowTransform;
use crate::options::{BicorParams, MadZeroFallback};
use crate::prep::RowStatus;
use crate::prep::select::{median, quantile};
use crate::prep::standardize::{center_unit_norm, scale_unit_norm};

/// Bicor row transform.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bicor {
    params: BicorParams,
}

impl Bicor {
    /// Create with validated parameters.
    pub fn new(params: BicorParams) -> Self {
        Self { params }
    }
}

impl RowTransform for Bicor {
    type Scratch = Vec<f64>;

    fn transform(&self, x: &[f64], out: &mut [f64], tmp: &mut Vec<f64>) -> RowStatus {
        if x.len() < 2 {
            out.fill(0.0);
            return RowStatus::Degenerate;
        }
        let (med, mad) = median_and_mad(x, tmp);
        // A true zero MAD requires a strict majority of identical values. At
        // the bottom of the exponent range, averaging zero and the smallest
        // positive deviation in an even row can also round to zero.
        if mad == 0.0
            && (x.len() % 2 != 0
                || med.abs() > 2.0 * f64::MIN_POSITIVE
                || x.iter().filter(|&&v| v == med).count() > x.len() / 2)
        {
            return match self.params.mad_zero_fallback {
                MadZeroFallback::Pearson => center_unit_norm(x, out),
                MadZeroFallback::Nan => {
                    out.fill(0.0);
                    RowStatus::Degenerate
                }
            };
        }
        let interpolates = x.len() % 2 == 0 || self.params.max_p_outliers < 1.0;
        let (lo, hi) = self.side_scales(x, med, 9.0 * mad, tmp);
        // Above 32 MAD, rounding an interpolated centre or quantile can
        // already cost five bits of a typical deviation.
        if !mad.is_normal()
            || !lo.is_finite()
            || !hi.is_finite()
            || med.abs() > LIMIT
            || (interpolates && med.abs() > 32.0 * mad)
        {
            return self.transform_relative(x, out, tmp, med);
        }
        for (o, &v) in out.iter_mut().zip(x) {
            *o = weighted(v - med, lo, hi);
        }
        scale_unit_norm(out, true)
    }
}

// Move the working exponent by more than the 53 bits of a significand.
const SCALE: f64 = (1_u128 << 64) as f64;
const LIMIT: f64 = f64::MAX / SCALE;

fn median_and_mad(x: &[f64], tmp: &mut Vec<f64>) -> (f64, f64) {
    tmp.clear();
    tmp.extend_from_slice(x);
    let med = median(tmp);
    tmp.iter_mut().zip(x).for_each(|(t, &v)| *t = (v - med).abs());
    let mad = median(tmp);
    (med, mad)
}

fn weighted(d: f64, lo: f64, hi: f64) -> f64 {
    let u = d / if d < 0.0 { lo } else { hi };
    let w = if u.abs() < 1.0 { (1.0 - u * u) * (1.0 - u * u) } else { 0.0 };
    d * w
}

impl Bicor {
    // Interpolate small residuals so a large offset cannot swallow a
    // fractional median. Power-of-two scaling leaves the weights invariant.
    #[cold]
    fn transform_relative(&self, x: &[f64], out: &mut [f64], tmp: &mut Vec<f64>, origin: f64) -> RowStatus {
        let origin = if origin.is_finite() { origin } else { 0.0 };
        let can_expand = x.iter().all(|v| v.abs() < LIMIT / SCALE);
        let factor = if can_expand { SCALE } else { 1.0 / SCALE };
        for (o, &v) in out.iter_mut().zip(x) {
            *o = v * factor - origin * factor;
        }
        self.reweight(out, tmp);
        if !can_expand && out.iter().all(|d| d.abs() < f64::MIN_POSITIVE * SCALE) {
            // Only a tiny cluster survived. Restore its resolution without
            // letting already-excluded extreme values overflow the row.
            for (o, &v) in out.iter_mut().zip(x) {
                *o = (v * SCALE - origin * SCALE).clamp(-LIMIT, LIMIT);
            }
            self.reweight(out, tmp);
            for (o, &v) in out.iter_mut().zip(x) {
                if (v * SCALE - origin * SCALE).abs() >= LIMIT {
                    *o = 0.0;
                }
            }
        }
        scale_unit_norm(out, true)
    }

    fn reweight(&self, row: &mut [f64], tmp: &mut Vec<f64>) {
        let (med, mad) = median_and_mad(row, tmp);
        // The coarse pass may have rounded the central spread to zero.
        // Keep broad side scales usable until we know which values survive.
        let (lo, hi) = self.side_scales(row, med, 9.0 * mad.max(f64::MIN_POSITIVE), tmp);
        for v in row {
            *v = weighted(*v - med, lo, hi);
        }
    }

    /// Scales below and above the median (both 9·mad unless widened).
    fn side_scales(&self, x: &[f64], med: f64, base: f64, tmp: &mut Vec<f64>) -> (f64, f64) {
        let p = self.params.max_p_outliers;
        if p >= 1.0 {
            return (base, base);
        }
        tmp.clear();
        tmp.extend_from_slice(x);
        let q_lo = quantile(tmp, p);
        let q_hi = quantile(tmp, 1.0 - p);
        (base.max(2.0 * (med - q_lo)), base.max(2.0 * (q_hi - med)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outlier_is_downweighted() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 100.0];
        let mut out = [0.0; 7];
        let mut s = Vec::new();
        assert_eq!(Bicor::default().transform(&x, &mut out, &mut s), RowStatus::Ok);
        assert_eq!(out[6], 0.0);
    }

    #[test]
    fn mad_zero_fallback() {
        let x = [2.0, 2.0, 2.0, 2.0, 5.0];
        let mut out = [0.0; 5];
        let mut s = Vec::new();
        assert_eq!(Bicor::default().transform(&x, &mut out, &mut s), RowStatus::Ok);
        let nan = Bicor::new(BicorParams { mad_zero_fallback: MadZeroFallback::Nan, ..Default::default() });
        assert_eq!(nan.transform(&x, &mut out, &mut s), RowStatus::Degenerate);
    }

    fn check_same_transform(x: &[f64], transformed: &[f64]) {
        for p in [1.0, 0.1] {
            let method = Bicor::new(BicorParams { max_p_outliers: p, ..Default::default() });
            let mut a = vec![0.0; x.len()];
            let mut b = a.clone();
            let mut tmp = Vec::new();
            assert_eq!(method.transform(x, &mut a, &mut tmp), RowStatus::Ok);
            assert_eq!(method.transform(transformed, &mut b, &mut tmp), RowStatus::Ok);
            for (raw, scaled) in a.iter().zip(b) {
                assert!((raw - scaled).abs() < 1e-14, "{raw} vs {scaled}");
            }
        }
    }

    #[test]
    fn even_median_between_adjacent_values() {
        let x = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        check_same_transform(&x, &x.map(|v| v + 2f64.powi(52)));
    }

    #[test]
    fn weights_at_the_ends_of_the_exponent_range() {
        let x = [-7.0, -5.0, -1.0, 2.0, 3.0, 7.0];
        for scale in [f64::from_bits(1), 2f64.powi(1021)] {
            check_same_transform(&x, &x.map(|v| v * scale));
        }
    }

    #[test]
    fn a_rounded_mad_does_not_trigger_the_zero_mad_fallback() {
        let tiny = f64::from_bits(1);
        let method =
            Bicor::new(BicorParams { mad_zero_fallback: MadZeroFallback::Nan, ..Default::default() });
        let mut out = [0.0; 4];
        let mut tmp = Vec::new();
        assert_eq!(method.transform(&[0.0, tiny, 0.0, tiny], &mut out, &mut tmp), RowStatus::Ok);
        assert_eq!(out, [-0.5, 0.5, -0.5, 0.5]);
        assert_eq!(method.transform(&[0.0, tiny, tiny, tiny], &mut out, &mut tmp), RowStatus::Degenerate);
    }

    #[test]
    fn rejected_outlier_does_not_erase_a_tiny_central_cluster() {
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1e20];
        let mut tiny = x.map(|v| v * f64::from_bits(1));
        tiny[6] = f64::MAX;
        check_same_transform(&x, &tiny);
    }
}
