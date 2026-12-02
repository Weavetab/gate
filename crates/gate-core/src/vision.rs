use std::path::Path;

use image::imageops::FilterType;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::models::{ensure_file, DEFAULT_VISION_MODEL_URL, DEFAULT_VISION_TOK_URL};
use crate::{GateError, OptionScore};

const CLIP_SIZE: u32 = 224;
const CLIP_SEQ: usize = 77;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const LETTERBOX_RGB: image::Rgb<u8> = image::Rgb([123, 117, 104]);

pub(crate) const VISION_TEMP_DECIDE: f32 = 0.3;
pub(crate) const VISION_TEMP_SCORE: f32 = 0.3;
pub(crate) const VISION_PLATT_A: f32 = 2.7;
pub(crate) const VISION_PLATT_B: f32 = -0.1;

pub(crate) struct VisionEngine {
    session: Session,
    tokenizer: Tokenizer,
}

impl VisionEngine {
    pub fn load(
        env: &ort::environment::Environment,
        cache_dir: &Path,
        threads: usize,
    ) -> Result<Self, GateError> {
        let model_url = std::env::var("WEAVETAB_GATE_VISION_URL")
            .unwrap_or_else(|_| DEFAULT_VISION_MODEL_URL.to_string());
        let tok_url = std::env::var("WEAVETAB_GATE_VISION_TOK_URL")
            .unwrap_or_else(|_| DEFAULT_VISION_TOK_URL.to_string());

        let model_path = ensure_file(cache_dir, "vision/gate_v20_i8.onnx", &model_url)?;
        let tok_path = ensure_file(cache_dir, "vision/gate_v20_tok.json", &tok_url)?;

        let session = Session::builder(env)?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .commit_from_file(model_path)?;
        let tokenizer = Tokenizer::from_file(tok_path)
            .map_err(|e| GateError::Tokenizer(e.to_string()))?;

        Ok(Self { session, tokenizer })
    }

    fn run_logits_batch(
        &mut self,
        imgs: &[&[u8]],
        prompts: &[String],
    ) -> Result<Vec<Vec<f32>>, GateError> {
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        let b = imgs.len();
        let n = prompts.len();

        let mut all_ids = Vec::with_capacity(n * CLIP_SEQ);
        let mut all_mask = Vec::with_capacity(n * CLIP_SEQ);
        for prompt in prompts {
            let enc = self
                .tokenizer
                .encode(prompt.as_str(), true)
                .map_err(|e| GateError::Tokenizer(e.to_string()))?;
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            for i in 0..CLIP_SEQ {
                all_ids.push(ids.get(i).copied().unwrap_or(0) as i64);
                all_mask.push(mask.get(i).copied().unwrap_or(0) as i64);
            }
        }

        let plane = 3 * (CLIP_SIZE * CLIP_SIZE) as usize;
        let mut batch_pix = Vec::with_capacity(b * plane);
        for &img_bytes in imgs {
            batch_pix.extend_from_slice(&preprocess_image(img_bytes)?);
        }

        let ids_t = Tensor::from_array(([n, CLIP_SEQ], all_ids))?;
        let mask_t = Tensor::from_array(([n, CLIP_SEQ], all_mask))?;
        let pix_t = Tensor::from_array(([b, 3, CLIP_SIZE as usize, CLIP_SIZE as usize], batch_pix))?;

        let outputs = self.session.run(ort::inputs![
            "input_ids" => ids_t,
            "attention_mask" => mask_t,
            "pixel_values" => pix_t,
        ])?;

        // TinyCLIP exports logits_per_image [B, N]
        let (_shape, raw) = outputs[0].try_extract_tensor::<f32>()?;
        if raw.len() < b * n {
            return Err(GateError::Inference(format!(
                "expected at least {} vision logits, got {}",
                b * n,
                raw.len()
            )));
        }
        let stride = raw.len() / b;
        Ok((0..b)
            .map(|row| raw[row * stride..row * stride + n].to_vec())
            .collect())
    }

    fn rank_prompts_batch(
        &mut self,
        imgs: &[&[u8]],
        labels: &[&str],
        prompts: &[String],
        temp: f32,
    ) -> Result<Vec<Vec<OptionScore>>, GateError> {
        let batch_logits = self.run_logits_batch(imgs, prompts)?;
        Ok(batch_logits
            .into_iter()
            .map(|logits| {
                let probs = softmax(&logits, temp);
                let mut scored: Vec<OptionScore> = labels
                    .iter()
                    .zip(probs)
                    .map(|(&label, score)| OptionScore {
                        label: label.to_string(),
                        score,
                    })
                    .collect();
                scored.sort_by(|a, b| b.score.total_cmp(&a.score));
                scored
            })
            .collect())
    }

    pub fn classify(
        &mut self,
        img_bytes: &[u8],
        choices: &[&str],
    ) -> Result<Vec<OptionScore>, GateError> {
        let mut out = self.classify_batch(&[img_bytes], choices)?;
        Ok(out.pop().unwrap_or_default())
    }

    pub fn classify_batch(
        &mut self,
        imgs: &[&[u8]],
        choices: &[&str],
    ) -> Result<Vec<Vec<OptionScore>>, GateError> {
        let prompts: Vec<String> = choices.iter().map(|c| c.replace('_', " ")).collect();
        self.rank_prompts_batch(imgs, choices, &prompts, VISION_TEMP_DECIDE)
    }

    pub fn score_batch(
        &mut self,
        imgs: &[&[u8]],
        levels: &[&str],
    ) -> Result<Vec<Vec<OptionScore>>, GateError> {
        let prompts: Vec<String> = levels
            .iter()
            .map(|c| format!("visual state: {}", c.replace('_', " ")))
            .collect();
        self.rank_prompts_batch(imgs, levels, &prompts, VISION_TEMP_SCORE)
    }

    pub fn yes_no(&mut self, img_bytes: &[u8], question: &str) -> Result<f32, GateError> {
        let core = extract_visual_subject(question);
        let prompts = [
            format!("a screenshot or photo of {core}"),
            format!("an unrelated image without {core}"),
        ];
        let logits = &self.run_logits_batch(&[img_bytes], &prompts)?[0];
        let z = (VISION_PLATT_A * (logits[0] - logits[1]) + VISION_PLATT_B).clamp(-12.0, 12.0);
        Ok((1.0 / (1.0 + (-z).exp())).clamp(0.01, 0.99))
    }
}

pub(crate) fn extract_visual_subject(question: &str) -> String {
    let mut s = question.trim().trim_end_matches('?').trim();
    let lower = s.to_ascii_lowercase();
    for prefix in [
        "does this screenshot show ",
        "does this image show ",
        "does this show ",
        "is this screenshot ",
        "is this image ",
        "is this ",
        "are there ",
        "can you see ",
    ] {
        if lower.starts_with(prefix) {
            s = s[prefix.len()..].trim();
            break;
        }
    }
    if s.is_empty() {
        question.trim().to_string()
    } else {
        s.to_string()
    }
}

pub(crate) fn preprocess_image(bytes: &[u8]) -> Result<Vec<f32>, GateError> {
    let img = image::load_from_memory(bytes).map_err(|e| GateError::Image(e.to_string()))?;
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return Err(GateError::Image("empty image dimensions".into()));
    }

    let scale = (CLIP_SIZE as f32 / w as f32).min(CLIP_SIZE as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as u32).clamp(1, CLIP_SIZE);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, CLIP_SIZE);

    let resized = img.resize_exact(nw, nh, FilterType::CatmullRom).to_rgb8();
    let mut canvas = image::RgbImage::from_pixel(CLIP_SIZE, CLIP_SIZE, LETTERBOX_RGB);
    let ox = (CLIP_SIZE - nw) / 2;
    let oy = (CLIP_SIZE - nh) / 2;
    image::imageops::overlay(&mut canvas, &resized, ox as i64, oy as i64);

    let plane = (CLIP_SIZE * CLIP_SIZE) as usize;
    let mut chw = vec![0.0f32; 3 * plane];
    for (idx, p) in canvas.pixels().enumerate() {
        chw[idx] = (p[0] as f32 / 255.0 - MEAN[0]) / STD[0];
        chw[plane + idx] = (p[1] as f32 / 255.0 - MEAN[1]) / STD[1];
        chw[2 * plane + idx] = (p[2] as f32 / 255.0 - MEAN[2]) / STD[2];
    }
    Ok(chw)
}

fn softmax(logits: &[f32], temp: f32) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| ((x - max_v) / temp).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-9);
    exps.into_iter().map(|e| e / sum).collect()
}
