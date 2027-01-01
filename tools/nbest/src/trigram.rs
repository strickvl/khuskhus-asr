//! Optional text-only score for each nonblank token in the acoustic shortlist.
use crate::Result;
use std::fs;

pub struct Trigram {
    pub vocab: u32,
    bigrams: Vec<u8>,
    backoff: Vec<u8>,
    keys: Vec<u64>,
    trigrams: Vec<u8>,
}

impl Trigram {
    pub fn load(path: &str) -> Result<Self> {
        Self::parse(&fs::read(path)?)
    }

    fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 12 {
            return Err("bad trigram header".into());
        }
        let width: usize = match &data[..4] {
            b"NE01" => 4,
            b"NE02" => 8,
            _ => return Err("unknown trigram format".into()),
        };
        let vocab = u32::from_le_bytes(data[4..8].try_into()?);
        let n = u32::from_le_bytes(data[8..12].try_into()?) as usize;
        if !(3..=u16::MAX as u32).contains(&vocab) {
            return Err("invalid trigram vocabulary".into());
        }
        let capacity = u64::from(vocab).pow(3);
        if (width == 4 && capacity > 1 << 32) || n as u64 > capacity {
            return Err("invalid trigram shape".into());
        }
        let slots = vocab.pow(2) as usize;
        if data.len() as u64 != 12 + 2 * slots as u64 + (width + 1) as u64 * n as u64 {
            return Err("truncated or oversized trigram model".into());
        }
        let rest = &data[12 + 2 * slots..];
        let keys: Vec<u64> = rest[..width * n]
            .chunks_exact(width)
            .map(|a| match width {
                4 => u64::from(u32::from_le_bytes(a.try_into().unwrap())),
                _ => u64::from_le_bytes(a.try_into().unwrap()),
            })
            .collect();
        if keys.windows(2).any(|p| p[0] >= p[1]) || keys.last().is_some_and(|&k| k >= capacity) {
            return Err("out-of-order or out-of-range trigram table".into());
        }
        Ok(Self {
            vocab,
            bigrams: data[12..12 + slots].to_vec(),
            backoff: data[12 + slots..12 + 2 * slots].to_vec(),
            keys,
            trigrams: rest[width * n..].to_vec(),
        })
    }

    pub fn logp(&self, a: u32, b: u32, c: u32) -> f32 {
        let v = self.vocab;
        let history = a * v + b;
        let key = u64::from(history) * u64::from(v) + u64::from(c);
        let cost = match self.keys.binary_search(&key) {
            Ok(j) => self.trigrams[j] as f32,
            Err(_) => {
                self.backoff[history as usize] as f32 + self.bigrams[(b * v + c) as usize] as f32
            }
        };
        -cost / 12.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn high_trigram_id_does_not_wrap() {
        let v = 1626u32;
        let key = u64::from(v).pow(3) - 1;
        assert!(key > u64::from(u32::MAX));
        let mut bytes = b"NE02".to_vec();
        bytes.extend(v.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.resize(12 + 2 * v.pow(2) as usize, 12);
        bytes.extend(key.to_le_bytes());
        bytes.push(6);
        let lm = Trigram::parse(&bytes).unwrap();
        assert_eq!(lm.logp(v - 1, v - 1, v - 1), -0.5);
        assert_eq!(lm.logp(v - 1, v - 1, v - 2), -2.);
        bytes[3] = b'1';
        assert!(Trigram::parse(&bytes).is_err());
    }

    #[test]
    fn exact_and_backoff() {
        let mut bytes = b"NE01".to_vec();
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend([24; 16]);
        bytes.extend([12; 16]);
        bytes.extend(23u32.to_le_bytes()); // 1,1,3
        bytes.push(6);
        let lm = Trigram::parse(&bytes).unwrap();
        assert_eq!(lm.logp(1, 1, 3), -0.5);
        assert_eq!(lm.logp(1, 1, 2), -3.0);
        bytes.pop();
        assert!(Trigram::parse(&bytes).is_err());
    }
}
