use std::env;
use std::io::{self, BufRead, Write};
use std::time::Instant;
use tinyasr::{Event, Models, Options, SAMPLE_RATE, Session, Transcription, Word};

fn read_pcm(r: &mut impl BufRead) -> io::Result<Option<Vec<f32>>> {
    if r.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut header = [0; 4];
    r.read_exact(&mut header)?;
    let n = u32::from_le_bytes(header) as usize;
    if n == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty recording",
        ));
    }
    // Keep only one full input buffer, even for an hours-long recording.
    let mut pcm = vec![0.0f32; n];
    let mut bytes = [0u8; 16384];
    for block in pcm.chunks_mut(bytes.len() / 4) {
        let data = &mut bytes[..block.len() * 4];
        r.read_exact(data)?;
        for (sample, &b) in block.iter_mut().zip(data.as_chunks::<4>().0) {
            *sample = f32::from_le_bytes(b);
            if !sample.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-finite sample",
                ));
            }
        }
    }
    Ok(Some(pcm))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[derive(Default)]
struct ClipResult {
    words: Vec<Word>,
    chunks: usize,
    partial_count: usize,
    tail_partial_count: usize,
    first_partial_audio_s: Option<f64>,
}

impl ClipResult {
    // A finish event can revise the final text, but cannot be a live preview.
    fn accept(&mut self, events: Vec<Event>, samples_seen: Option<usize>) {
        if samples_seen.is_some() {
            self.chunks += 1;
        }
        for event in events {
            match event {
                Event::Commit(words) => self.words.extend(words),
                Event::Replace(words) => self.words = words,
                Event::Partial { open, tail } => {
                    let Some(n) = samples_seen else { continue };
                    let visible = |word: &Word| !word.text.trim().is_empty();
                    let has_tail = tail.iter().any(visible);
                    if has_tail || open.iter().any(visible) {
                        self.partial_count += 1;
                        self.tail_partial_count += usize::from(has_tail);
                        self.first_partial_audio_s
                            .get_or_insert(n as f64 / SAMPLE_RATE as f64);
                    }
                }
                Event::Eou { .. } => {}
            }
        }
    }

    fn stream_fields(&self, chunk_ms: u32) -> String {
        let first = self
            .first_partial_audio_s
            .map_or_else(|| "null".to_owned(), |s| format!("{s:.4}"));
        format!(
            r#","mode":"stream","final_pass":"redecoded","chunk_ms":{chunk_ms},"chunks":{},"partial_count":{},"tail_partial_count":{},"first_partial_audio_s":{first}"#,
            self.chunks, self.partial_count, self.tail_partial_count
        )
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(7).map(String::as_str).unwrap_or("file");
    if !(4..=8).contains(&args.len()) || !matches!(mode, "file" | "stream") {
        eprintln!(
            "Usage: tinyasr-eval <model.tzf> <silero_vad.onnx> <lang> [beam=4] [threads=4] [emit_words=0] [file|stream]"
        );
        std::process::exit(2);
    }
    let model_path = &args[1];
    let vad_path = &args[2];
    let lang = &args[3];
    let beam: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
    let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
    let emit_words: bool = args
        .get(6)
        .map(|s| s == "1" || s == "words")
        .unwrap_or(false);

    let mut models =
        Models::load_file(model_path, vad_path).map_err(|e| format!("load_file failed: {e}"))?;
    models.set_threads(threads);
    eprintln!(
        "[tinyasr-eval] loaded {} | langs={:?} | chunk_ms={} | beam={} | threads={} | words={} | mode={mode}",
        model_path,
        models.langs(),
        models.chunk_ms(),
        beam,
        threads,
        emit_words
    );

    let mut stdin = io::stdin().lock();
    let mut stdout = io::BufWriter::new(io::stdout().lock());

    while let Some(pcm) = read_pcm(&mut stdin)? {
        let n = pcm.len();
        let t0 = Instant::now();
        let mut result = ClipResult::default();
        if mode == "stream" {
            let chunk_samples = models.chunk_ms() as usize * SAMPLE_RATE as usize / 1000;
            if chunk_samples == 0 {
                return Err("model has no streaming chunk size".into());
            }
            let mut session = Session::new(
                &models,
                lang,
                Options {
                    beam,
                    ..Options::default()
                },
            )?;
            let mut seen = 0;
            for chunk in pcm.chunks(chunk_samples) {
                seen += chunk.len();
                result.accept(session.push(chunk), Some(seen));
            }
            result.accept(session.finish(), None);
        } else {
            let mut tr = Transcription::new(&models, lang, beam)
                .map_err(|e| format!("Transcription::new failed: {e}"))?;
            tr.push(&pcm);
            drop(pcm);
            tr.finish();
            result.words.extend(tr.flatten());
        }
        let mut full_text = String::new();
        let mut words_json = String::new();
        if emit_words {
            words_json.push_str(",\"words\":[");
        }
        let mut first_w = true;
        for w in &result.words {
            let t = w.text.trim();
            if t.is_empty() {
                continue;
            }
            if !full_text.is_empty() && !w.join {
                full_text.push(' ');
            }
            full_text.push_str(t);
            if emit_words {
                if !first_w {
                    words_json.push(',');
                }
                first_w = false;
                words_json.push_str(&format!(
                    "{{\"t\":\"{}\",\"s\":{:.3},\"e\":{:.3}}}",
                    json_escape(t),
                    w.start,
                    w.end
                ));
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let diagnostics = if mode == "stream" {
            result.stream_fields(models.chunk_ms())
        } else {
            String::new()
        };
        if emit_words {
            words_json.push(']');
        }
        writeln!(
            stdout,
            "{{\"text\":\"{}\",\"elapsed_s\":{elapsed:.6},\"audio_s\":{:.4}{words_json}{diagnostics}}}",
            json_escape(&full_text),
            n as f64 / SAMPLE_RATE as f64
        )?;
        stdout.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_multiple_clips_across_buffer_boundaries() {
        let mut wire = Vec::new();
        for n in [4097u32, 1] {
            wire.extend(n.to_le_bytes());
            for i in 0..n {
                wire.extend((i as f32).to_le_bytes());
            }
        }
        let mut input = wire.as_slice();
        let first = read_pcm(&mut input).unwrap().unwrap();
        assert_eq!(first.len(), 4097);
        assert_eq!(first[4096], 4096.0);
        assert_eq!(read_pcm(&mut input).unwrap().unwrap(), [0.0]);
        assert!(read_pcm(&mut input).unwrap().is_none());
    }

    #[test]
    fn rejects_incomplete_or_invalid_frames() {
        for data in [
            &[1, 0][..],
            &[1, 0, 0, 0, 0],
            &[0, 0, 0, 0],
            &[1, 0, 0, 0, 0, 0, 128, 127],
        ] {
            assert!(read_pcm(&mut &data[..]).is_err());
        }
    }

    fn word(text: &str) -> Word {
        Word {
            text: text.into(),
            start: 0.0,
            end: 0.3,
            join: false,
        }
    }

    #[test]
    fn previews_are_timed_at_chunk_end_and_kept_out_of_final_text() {
        let mut r = ClipResult::default();
        let partial = |open, tail| Event::Partial { open, tail };
        r.accept(vec![partial(vec![], vec![])], Some(5120));
        assert!(
            r.stream_fields(320)
                .ends_with("\"first_partial_audio_s\":null")
        );
        r.accept(vec![partial(vec![], vec![word("नम")])], Some(10240));
        r.accept(vec![partial(vec![word("नमस्ते")], vec![])], Some(10750));
        r.accept(
            vec![
                partial(vec![], vec![word("ignored")]),
                Event::Commit(vec![word("नमस्ते।")]),
            ],
            None,
        );
        assert_eq!(r.first_partial_audio_s, Some(0.64));
        assert_eq!((r.chunks, r.partial_count, r.tail_partial_count), (3, 2, 1));
        assert_eq!(r.words, [word("नमस्ते।")]);
    }

    #[test]
    fn final_replacement_supersedes_all_commits() {
        let mut r = ClipResult::default();
        r.accept(
            vec![
                Event::Commit(vec![word("कुरा")]),
                Event::Commit(vec![word("कानी")]),
            ],
            Some(5120),
        );
        assert_eq!(r.words, [word("कुरा"), word("कानी")]);
        r.accept(vec![Event::Replace(vec![word("कुराकानी।")])], None);
        assert_eq!(r.words, [word("कुराकानी।")]);
    }
}
