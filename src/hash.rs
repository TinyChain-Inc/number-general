use async_hash::{Digest, Hash, Output};

use super::{normalized_f64_bits, Boolean, Complex, Float, Int, Number, UInt};

impl<D: Digest> Hash<D> for Number {
    fn hash(self) -> Output<D> {
        // Canonical inputs have distinct widths: 1, 8, 9, and 16 bytes.
        match self {
            Self::Bool(b) => Hash::<D>::hash(b),
            Self::Complex(c) => {
                let c: num::Complex<f64> = c.into();
                let mut digest = D::new();
                digest.update(normalized_f64_bits(c.re).to_be_bytes());
                digest.update(normalized_f64_bits(c.im).to_be_bytes());
                digest.finalize()
            }
            Self::Float(f) => Hash::<D>::hash(normalized_f64_bits(f64::from(f))),
            Self::Int(_) | Self::UInt(_) => {
                // A signed nine-byte integer covers both i64 and u64 losslessly.
                let bytes = self.integer().to_be_bytes();
                D::digest(&bytes[bytes.len() - 9..])
            }
        }
    }
}

impl<D: Digest> Hash<D> for Boolean {
    fn hash(self) -> Output<D> {
        Hash::<D>::hash(bool::from(self))
    }
}

impl<D: Digest> Hash<D> for Complex {
    fn hash(self) -> Output<D> {
        match self {
            Self::C32(c) => Hash::<D>::hash([c.re, c.im]),
            Self::C64(c) => Hash::<D>::hash([c.re, c.im]),
        }
    }
}

impl<D: Digest> Hash<D> for Float {
    fn hash(self) -> Output<D> {
        match self {
            Self::F32(f) => Hash::<D>::hash(f),
            Self::F64(f) => Hash::<D>::hash(f),
        }
    }
}

impl<D: Digest> Hash<D> for Int {
    fn hash(self) -> Output<D> {
        match self {
            Self::I8(i) => Hash::<D>::hash(i),
            Self::I16(i) => Hash::<D>::hash(i),
            Self::I32(i) => Hash::<D>::hash(i),
            Self::I64(i) => Hash::<D>::hash(i),
        }
    }
}

impl<D: Digest> Hash<D> for UInt {
    fn hash(self) -> Output<D> {
        match self {
            Self::U8(u) => Hash::<D>::hash(u),
            Self::U16(u) => Hash::<D>::hash(u),
            Self::U32(u) => Hash::<D>::hash(u),
            Self::U64(u) => Hash::<D>::hash(u),
        }
    }
}

#[cfg(test)]
mod tests {
    use async_hash::Sha256;

    use super::*;

    #[test]
    fn digest_distinguishes_number_families_and_normalizes_widths() {
        let digest = Hash::<Sha256>::hash;
        assert_ne!(digest(Number::from(-1_i64)), digest(Number::from(u64::MAX)));
        assert_ne!(
            digest(Number::from(1.0_f64)),
            digest(Number::from(1.0_f64.to_bits()))
        );

        assert_ne!(digest(Number::from(1_u64)), digest(Number::from(1.0_f64)));
        assert_ne!(digest(Number::from(true)), digest(Number::from(1_u64)));
        assert_ne!(
            digest(Number::from([1.0_f64, 0.0])),
            digest(Number::from(1.0_f64))
        );
        assert_ne!(
            digest(Number::from([0.0_f64, 1.0])),
            digest(Number::from(1.0_f64.to_bits()))
        );

        assert_eq!(digest(Number::from(7_i8)), digest(Number::from(7_u64)));
        assert_eq!(
            digest(Number::from(0.1_f32)),
            digest(Number::from(f64::from(0.1_f32)))
        );

        assert_eq!(
            digest(Number::from(-0.0_f64)),
            digest(Number::from(0.0_f32))
        );
    }
}
