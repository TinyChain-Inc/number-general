use async_hash::{Digest, Hash, Output};

use super::{normalized_f64_bits, Boolean, Complex, Float, Int, Number, UInt};

impl<D: Digest> Hash<D> for Number {
    fn hash(self) -> Output<D> {
        // Canonical inputs have distinct widths: 1, 8, 9, and 16 bytes.
        match self {
            Self::Bool(b) => Hash::<D>::hash(b),
            Self::Complex(c) => Hash::<D>::hash(c),
            Self::Float(f) => Hash::<D>::hash(f),
            Self::Int(i) => Hash::<D>::hash(i),
            Self::UInt(u) => Hash::<D>::hash(u),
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
        let c: num::Complex<f64> = self.into();
        let mut digest = D::new();
        digest.update(normalized_f64_bits(c.re).to_be_bytes());
        digest.update(normalized_f64_bits(c.im).to_be_bytes());
        digest.finalize()
    }
}

impl<D: Digest> Hash<D> for Float {
    fn hash(self) -> Output<D> {
        Hash::<D>::hash(normalized_f64_bits(f64::from(self)))
    }
}

impl<D: Digest> Hash<D> for Int {
    fn hash(self) -> Output<D> {
        hash_integer::<D>(i128::from(i64::from(self)))
    }
}

impl<D: Digest> Hash<D> for UInt {
    fn hash(self) -> Output<D> {
        hash_integer::<D>(i128::from(u64::from(self)))
    }
}

fn hash_integer<D: Digest>(integer: i128) -> Output<D> {
    // A signed nine-byte integer covers both i64 and u64 losslessly.
    let bytes = integer.to_be_bytes();
    D::digest(&bytes[bytes.len() - 9..])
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

    #[test]
    fn zero_digests_normalize_native_widths_and_remain_distinct_from_absence() {
        let integer = Hash::<Sha256>::hash(Number::from(0_i64));
        for zero in [Int::I8(0), Int::I16(0), Int::I32(0), Int::I64(0)] {
            assert_eq!(Hash::<Sha256>::hash(zero), integer);
        }

        for zero in [UInt::U8(0), UInt::U16(0), UInt::U32(0), UInt::U64(0)] {
            assert_eq!(Hash::<Sha256>::hash(zero), integer);
        }

        let float = Hash::<Sha256>::hash(Number::from(0.0_f64));
        for zero in [
            Float::F32(0.0),
            Float::F32(-0.0),
            Float::F64(0.0),
            Float::F64(-0.0),
        ] {
            assert_eq!(Hash::<Sha256>::hash(zero), float);
        }

        let complex = Hash::<Sha256>::hash(Number::from([0.0_f64, 0.0]));
        assert_eq!(
            Hash::<Sha256>::hash(Complex::from([-0.0_f32, 0.0])),
            complex
        );
        assert_eq!(
            Hash::<Sha256>::hash(Complex::from([0.0_f64, -0.0])),
            complex
        );

        let absent = Hash::<Sha256>::hash(None::<Number>);
        for present in [
            integer,
            float,
            complex,
            Hash::<Sha256>::hash(Number::from(false)),
        ] {
            assert_ne!(present, absent);
        }
    }
}
