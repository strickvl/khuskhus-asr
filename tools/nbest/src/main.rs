mod trigram;

use serde_json::{Value, json};
use std::collections::HashSet;
use std::env;
use std::error::Error;
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::time::Instant;
use tinyasr::{Models, SAMPLE_RATE, Transcription};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn check_audio(rate: u32, channels: u32) -> Result<()> {
    if rate != SAMPLE_RATE || channels != 1 {
        return Err(format!("expected 16 kHz mono, got {rate} Hz with {channels} channels").into());
    }
    Ok(())
}

fn read_audio(path: &Path) -> Result<Vec<f32>> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let pcm: Vec<f32> = match ext.to_ascii_lowercase().as_str() {
        "flac" => {
            let mut reader = claxon::FlacReader::open(path)?;
            let info = reader.streaminfo();
            check_audio(info.sample_rate, info.channels)?;
            let scale = 2.0_f32.powi(info.bits_per_sample as i32 - 1);
            let audio = reader
                .samples()
                .map(|s| s.map(|x| x as f32 / scale))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if info.samples.is_some_and(|n| n != audio.len() as u64) {
                return Err("incomplete FLAC".into());
            }
            audio
        }
        "wav" => {
            let mut reader = hound::WavReader::open(path)?;
            let spec = reader.spec();
            check_audio(spec.sample_rate, spec.channels.into())?;
            match spec.sample_format {
                hound::SampleFormat::Float => reader
                    .samples::<f32>()
                    .collect::<std::result::Result<_, _>>()?,
                hound::SampleFormat::Int => {
                    let scale = 2.0_f32.powi(spec.bits_per_sample as i32 - 1);
                    reader
                        .samples::<i32>()
                        .map(|s| s.map(|x| x as f32 / scale))
                        .collect::<std::result::Result<_, _>>()?
                }
            }
        }
        _ => return Err("audio must be a .wav or .flac path".into()),
    };
    if pcm.is_empty() || pcm.iter().any(|x| !x.is_finite()) {
        return Err("audio is empty or non-finite".into());
    }
    Ok(pcm)
}

// Only the best alignment score for a formatted string survives. A stable sort
// keeps the original file decoder's first result first even on an exact tie.
fn combine(pieces: &[Vec<(String, f32)>], k: usize) -> Vec<(String, f64)> {
    let mut ranked = vec![(String::new(), 0.0)];
    for piece in pieces {
        let mut pairs = Vec::new();
        for (prefix, prefix_score) in &ranked {
            for (suffix, score) in piece {
                pairs.push((prefix, suffix, prefix_score + f64::from(*score)));
            }
        }
        pairs.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut seen = HashSet::new();
        ranked = pairs
            .into_iter()
            .filter_map(|(prefix, suffix, score)| {
                let space = if prefix.is_empty() || suffix.is_empty() {
                    ""
                } else {
                    " "
                };
                let text = format!("{prefix}{space}{suffix}");
                seen.insert(text.clone()).then_some((text, score))
            })
            .take(k)
            .collect();
    }
    ranked
}

struct Decoder {
    models: Models,
    lang: String,
    beam: usize,
    k: usize,
    check_top1: bool,
}

impl Decoder {
    fn decode(&self, req: &Value) -> Result<Value> {
        let path = req["audio"].as_str().ok_or("missing audio path")?;
        let pcm = read_audio(Path::new(path))?;
        self.decode_pcm(&pcm, &req["id"])
    }

    fn decode_pcm(&self, pcm: &[f32], id: &Value) -> Result<Value> {
        let start = Instant::now();
        let pieces = self.models.tdt_nbest(pcm, &self.lang, self.beam, self.k)?;
        let ranked = combine(&pieces, self.k);
        let elapsed = start.elapsed().as_secs_f64();
        let hyp = &ranked.first().ok_or("no hypotheses")?.0;
        if ranked.iter().any(|(_, score)| !score.is_finite()) {
            return Err("non-finite TDT score".into());
        }
        if self.check_top1 {
            let mut tr = Transcription::new(&self.models, &self.lang, self.beam)?;
            tr.push(pcm);
            tr.finish();
            let mut expected = String::new();
            for w in tr.flatten() {
                let t = w.text.trim();
                if t.is_empty() {
                    continue;
                }
                if !expected.is_empty() && !w.join {
                    expected.push(' ');
                }
                expected.push_str(t);
            }
            if expected != *hyp {
                return Err("n-best winner differs from file-mode decoding".into());
            }
        }
        let nbest: Vec<Value> = ranked
            .iter()
            .map(|(text, score)| json!({"text": text, "score": score}))
            .collect();
        Ok(json!({
            "id": id, "hyp": hyp, "nbest": nbest, "pieces": pieces.len(),
            "audio_s": pcm.len() as f64 / SAMPLE_RATE as f64, "elapsed_s": elapsed,
        }))
    }
}

fn main() -> Result<()> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    let pcm_mode = args.last().is_some_and(|s| s == "--pcm");
    if pcm_mode {
        args.pop();
    }
    let fusion = if args.get(6).is_some_and(|v| v == "--fusion") && args.len() == 10 {
        let config = (
            trigram::Trigram::load(&args[7])?,
            args[8].parse::<f32>()?,
            args[9].parse::<f32>()?,
        );
        if !config.1.is_finite() || !config.2.is_finite() || config.1 < 0.0 {
            return Err("invalid fusion parameters".into());
        }
        args.truncate(6);
        Some(config)
    } else {
        None
    };
    let check_top1 = args.last().is_some_and(|s| s == "--check-top1");
    if check_top1 {
        args.pop();
    }
    let [model, vad, lang, beam, k, threads] = args.as_slice() else {
        return Err(
            "usage: nbest MODEL.tzf VAD.onnx LANG BEAM K THREADS [--check-top1 | --fusion LM SCALE BONUS] [--pcm]".into(),
        );
    };
    let (beam, k, threads): (usize, usize, usize) = (beam.parse()?, k.parse()?, threads.parse()?);
    if beam < 2 || k == 0 || threads == 0 {
        return Err("need beam >= 2, K >= 1 and threads >= 1".into());
    }
    let mut models = Models::load_file(model, vad)?;
    if let Some((lm, scale, bonus)) = fusion {
        models.set_token_bonus(lm.vocab as usize, move |a, b, c| {
            scale * (lm.logp(a, b, c) + bonus)
        })?;
    }
    models.set_threads(threads);
    let decoder = Decoder {
        models,
        lang: lang.clone(),
        beam,
        k,
        check_top1,
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    if pcm_mode {
        let mut input = io::stdin().lock();
        while !input.fill_buf()?.is_empty() {
            let mut size = [0; 4];
            input.read_exact(&mut size)?;
            let n = u32::from_le_bytes(size) as usize;
            if n == 0 {
                return Err("empty recording".into());
            }
            let mut pcm = Vec::new();
            let mut block = [0u8; 16384];
            while pcm.len() < n {
                let bytes = (n - pcm.len()).min(block.len() / 4) * 4;
                input.read_exact(&mut block[..bytes])?;
                for &chunk in block[..bytes].as_chunks::<4>().0 {
                    let sample = f32::from_le_bytes(chunk);
                    if !sample.is_finite() {
                        return Err("non-finite sample".into());
                    }
                    pcm.push(sample);
                }
            }
            let response = decoder.decode_pcm(&pcm, &Value::Null)?;
            writeln!(out, "{response}")?;
            out.flush()?;
        }
        return Ok(());
    }
    for line in io::stdin().lock().lines() {
        let response = match serde_json::from_str::<Value>(&line?) {
            Ok(req) => decoder
                .decode(&req)
                .unwrap_or_else(|e| json!({"id": req["id"], "error": e.to_string()})),
            Err(e) => json!({"id": null, "error": e.to_string()}),
        };
        writeln!(out, "{response}")?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_best_score_for_identical_rendered_text() {
        let pieces = vec![
            vec![("नमस्ते".into(), -1.), (String::new(), -2.)],
            vec![("नेपाल".into(), -2.), ("नमस्ते नेपाल".into(), -3.)],
        ];
        let result = combine(&pieces, 4);
        assert_eq!(
            result,
            vec![
                ("नमस्ते नेपाल".into(), -3.),
                ("नमस्ते नमस्ते नेपाल".into(), -4.),
                ("नेपाल".into(), -4.)
            ]
        );
        assert_eq!(combine(&pieces, 1), result[..1]);
    }

    #[test]
    fn silence_and_ties_preserve_file_mode_first_choice() {
        assert_eq!(combine(&[], 3), vec![(String::new(), 0.)]);
        let pieces = vec![vec![("ब".into(), -1.), ("अ".into(), -1.)]];
        assert_eq!(combine(&pieces, 1)[0].0, "ब");
    }

    #[test]
    fn requires_mono_16khz() {
        assert!(check_audio(16_000, 1).is_ok());
        assert!(check_audio(16_000, 2).is_err());
        assert!(check_audio(8_000, 1).is_err());
    }
}
