//! The network a NAM player runs ("WaveNet", standard size), how it learns, and how it is saved.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use crate::math::*;

pub const DILATIONS: [usize; 10] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
const KERNEL: usize = 3;
pub const REACH: usize = 2 * 1023;
/// How many earlier samples the network hears.
pub const FIELD: usize = 2 * REACH;
pub const HEAD_SCALE: f32 = 0.02;

pub(crate) struct LayerAt {
    pub dilation: usize,
    pub conv: [Range<usize>; KERNEL],
    pub conv_bias: Range<usize>,
    pub mix: Range<usize>,
    pub one: Range<usize>,
    pub one_bias: Range<usize>,
}

pub(crate) struct Stack {
    ins: usize,
    ch: usize,
    head: usize,
    pub rechannel: Range<usize>,
    pub layers: Vec<LayerAt>,
    pub head_w: Range<usize>,
    pub head_bias: Option<Range<usize>>,
}

/// Where every weight lives in the flat list.
pub struct Shape {
    pub(crate) stacks: [Stack; 2],
    pub count: usize,
}

impl Shape {
    pub fn standard() -> Self {
        let mut at = 0;
        let mut take = |n: usize| {
            at += n;
            at - n..at
        };
        let mut stack = |ins: usize, ch: usize, head: usize, bias: bool| Stack {
            ins,
            ch,
            head,
            rechannel: take(ins * ch),
            layers: DILATIONS
                .iter()
                .map(|&dilation| LayerAt {
                    dilation,
                    conv: [take(ch * ch), take(ch * ch), take(ch * ch)],
                    conv_bias: take(ch),
                    mix: take(ch),
                    one: take(ch * ch),
                    one_bias: take(ch),
                })
                .collect(),
            head_w: take(ch * head),
            head_bias: bias.then(|| take(head)),
        };
        let stacks = [stack(1, 16, 8, false), stack(16, 8, 1, true)];
        Shape { stacks, count: at }
    }

    /// The same starting point the official trainer uses: evenly spread, scaled by the inputs.
    pub fn start(&self, rng: &mut Rng) -> Vec<f32> {
        let mut w = vec![0.0; self.count];
        let mut fill = |r: &Range<usize>, inputs: usize| {
            let b = 1.0 / (inputs as f32).sqrt();
            w[r.clone()].iter_mut().for_each(|v| *v = rng.range(-b, b));
        };
        for s in &self.stacks {
            fill(&s.rechannel, s.ins);
            for l in &s.layers {
                l.conv.iter().for_each(|c| fill(c, s.ch * KERNEL));
                fill(&l.conv_bias, s.ch * KERNEL);
                fill(&l.mix, 1);
                fill(&l.one, s.ch);
                fill(&l.one_bias, s.ch);
            }
            fill(&s.head_w, s.ch);
            if let Some(b) = &s.head_bias {
                fill(b, s.ch);
            }
        }
        w
    }

    /// Runs the network. `x` starts FIELD samples before the first result.
    pub fn run(&self, w: &[f32], x: &[f32], m: &mut Memory) {
        let ny = x.len() - FIELD;
        let Memory { inputs, acts, heads, out, .. } = m;
        for (k, s) in self.stacks.iter().enumerate() {
            let c = s.ch;
            // Rechannel into the first layer's input.
            let len = ny + REACH * (2 - k);
            let first = k * 10 + k; // each stack has 10 layer inputs and one final output
            let (before, after) = inputs.split_at_mut(first);
            reset(&mut after[0], len * c);
            apply(s.ins, c, &w[s.rechannel.clone()], if k == 0 { x } else { &before[first - 1] }, &mut after[0]);
            let (head_before, head_after) = heads.split_at_mut(k * 2);
            let (sum, rest) = head_after.split_first_mut().unwrap();
            reset(sum, ny * c);
            if k == 1 {
                sum.copy_from_slice(&head_before[1]);
            }
            for (i, l) in s.layers.iter().enumerate() {
                let (a, b) = after.split_at_mut(i + 1);
                let (input, output) = (&a[i], &mut b[0]);
                let act = &mut acts[k * 10 + i];
                let d = l.dilation;
                let n = input.len() / c - 2 * d;
                reset(act, n * c);
                for (j, r) in l.conv.iter().enumerate() {
                    apply(c, c, &w[r.clone()], &input[j * d * c..], act);
                }
                apply(1, c, &w[l.mix.clone()], &x[x.len() - n..], act);
                add_bias(&w[l.conv_bias.clone()], act);
                tanh(act);
                add(&act[(n - ny) * c..], sum);
                output.clear();
                output.extend_from_slice(&input[2 * d * c..]);
                apply(c, c, &w[l.one.clone()], act, output);
                add_bias(&w[l.one_bias.clone()], output);
            }
            let result = &mut rest[0];
            reset(result, ny * s.head);
            apply(c, s.head, &w[s.head_w.clone()], sum, result);
            if let Some(b) = &s.head_bias {
                add_bias(&w[b.clone()], result);
            }
        }
        out.clear();
        out.extend(heads[3].iter().map(|v| v * HEAD_SCALE));
    }

    /// Adds the gradient for `run`'s last result to `g`. `dy` says how the error changes with
    /// every output sample.
    fn learn(&self, w: &[f32], x: &[f32], dy: &[f32], m: &mut Memory, g: &mut [f32]) {
        let ny = dy.len();
        let Memory { inputs, acts, heads, d_out, d_in, d_act, turned, .. } = m;
        let mut d_head: Vec<f32> = dy.iter().map(|v| v * HEAD_SCALE).collect();
        d_out.clear();
        for (k, s) in self.stacks.iter().enumerate().rev() {
            let c = s.ch;
            // Head.
            outer(c, s.head, &heads[k * 2], &d_head, &mut g[s.head_w.clone()]);
            if let Some(b) = &s.head_bias {
                sum_frames(&d_head, &mut g[b.clone()]);
            }
            transpose(c, s.head, &w[s.head_w.clone()], turned);
            let mut d_sum = vec![0.0; ny * c];
            apply(s.head, c, turned, &d_head, &mut d_sum);
            if k == 1 {
                reset(d_out, ny * c); // nothing listens to the very last layer's output
            }
            for (i, l) in s.layers.iter().enumerate().rev() {
                let input = &inputs[k * 11 + i];
                let act = &acts[k * 10 + i];
                let d = l.dilation;
                let n = act.len() / c;
                reset(d_act, n * c);
                if k == 0 || i < 9 {
                    outer(c, c, act, d_out, &mut g[l.one.clone()]);
                    sum_frames(d_out, &mut g[l.one_bias.clone()]);
                    transpose(c, c, &w[l.one.clone()], turned);
                    apply(c, c, turned, d_out, d_act);
                }
                add(&d_sum, &mut d_act[(n - ny) * c..]);
                tanh_slope(act, d_act);
                sum_frames(d_act, &mut g[l.conv_bias.clone()]);
                outer(1, c, &x[x.len() - n..], d_act, &mut g[l.mix.clone()]);
                reset(d_in, input.len());
                d_in[2 * d * c..].copy_from_slice(d_out);
                for (j, r) in l.conv.iter().enumerate() {
                    outer(c, c, &input[j * d * c..], d_act, &mut g[r.clone()]);
                    transpose(c, c, &w[r.clone()], turned);
                    apply(c, c, turned, d_act, &mut d_in[j * d * c..(j * d + n) * c]);
                }
                std::mem::swap(d_in, d_out);
            }
            // Back through the rechannel to what came before.
            if k == 1 {
                outer(s.ins, c, &inputs[10], d_out, &mut g[s.rechannel.clone()]);
                transpose(s.ins, c, &w[s.rechannel.clone()], turned);
                let mut d = vec![0.0; d_out.len() / c * s.ins];
                apply(c, s.ins, turned, d_out, &mut d);
                *d_out = d;
                d_head = d_sum;
            } else {
                outer(1, c, x, d_out, &mut g[s.rechannel.clone()]);
            }
        }
    }

    /// Error (0 = perfect) of one stretch against the target, and its gradient.
    /// `target` lines up with the results; its first sample is only used by the treble part.
    pub fn error(&self, w: &[f32], x: &[f32], target: &[f32], scale: f32, m: &mut Memory, g: &mut [f32]) -> f64 {
        self.run(w, x, m);
        let ny = target.len();
        let mut dy = vec![0.0; ny];
        let mut total = 0.0f64;
        let mut last = 0.0;
        for i in 0..ny {
            let e = m.out[i] - target[i];
            total += (scale * e * e) as f64;
            dy[i] += 2.0 * scale * e;
            if i > 0 {
                // Treble counts extra, the ear notices it more than the plain error does.
                let p = e - TREBLE * last;
                total += (TREBLE_WEIGHT * scale * p * p) as f64;
                dy[i] += 2.0 * TREBLE_WEIGHT * scale * p;
                dy[i - 1] -= 2.0 * TREBLE_WEIGHT * scale * p * TREBLE;
            }
            last = e;
        }
        self.learn(w, x, &dy, m, g);
        total
    }

    /// The whole signal through the network, using every processor.
    pub fn play(&self, w: &[f32], x: &[f32], threads: usize) -> Vec<f32> {
        const PART: usize = 24000;
        let mut padded = vec![0.0; FIELD];
        padded.extend_from_slice(x);
        let mut out = vec![0.0; x.len()];
        let parts: Vec<_> = out.chunks_mut(PART).enumerate().map(|p| std::sync::Mutex::new(Some(p))).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut m = Memory::new();
                    while let Some(p) = parts.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let (i, o) = p.lock().unwrap().take().unwrap();
                        let at = i * PART;
                        self.run(w, &padded[at..at + FIELD + o.len()], &mut m);
                        o.copy_from_slice(&m.out);
                    }
                });
            }
        });
        out
    }

    /// Weights in the order NAM players read them. `gain` scales the output.
    pub fn export(&self, w: &[f32], gain: f32) -> Vec<f32> {
        let mut o = Vec::with_capacity(self.count + 1);
        for s in &self.stacks {
            let c = s.ch;
            let flat = |o: &mut Vec<f32>, r: &Range<usize>, ins: usize, outs: usize| {
                for y in 0..outs {
                    o.extend((0..ins).map(|x| w[r.start + x * outs + y]));
                }
            };
            flat(&mut o, &s.rechannel, s.ins, c);
            for l in &s.layers {
                for y in 0..c {
                    for x in 0..c {
                        o.extend(l.conv.iter().map(|r| w[r.start + x * c + y]));
                    }
                }
                o.extend_from_slice(&w[l.conv_bias.clone()]);
                o.extend_from_slice(&w[l.mix.clone()]);
                flat(&mut o, &l.one, c, c);
                o.extend_from_slice(&w[l.one_bias.clone()]);
            }
            flat(&mut o, &s.head_w, c, s.head);
            if let Some(b) = &s.head_bias {
                o.extend_from_slice(&w[b.clone()]);
            }
        }
        o.push(HEAD_SCALE * gain);
        o
    }

    pub fn nam(&self, w: &[f32], gain: f32, rate: f64, metadata: Value) -> Value {
        let layer = |input: usize, head: usize, ch: usize, bias: bool| {
            json!({
                "input_size": input, "condition_size": 1, "head_size": head, "channels": ch,
                "kernel_size": KERNEL, "dilations": DILATIONS, "activation": "Tanh",
                "gated": false, "head_bias": bias
            })
        };
        json!({
            "version": "0.5.0",
            "metadata": metadata,
            "architecture": "WaveNet",
            "config": {
                "layers": [layer(1, 8, 16, false), layer(16, 1, 8, true)],
                "head": null,
                "head_scale": HEAD_SCALE * gain
            },
            "weights": self.export(w, gain),
            "sample_rate": rate
        })
    }
}

pub const TREBLE: f32 = 0.95;
pub const TREBLE_WEIGHT: f32 = 1.0;

fn reset(v: &mut Vec<f32>, n: usize) {
    v.clear();
    v.resize(n, 0.0);
}

/// Working space for one thread.
pub struct Memory {
    inputs: Vec<Vec<f32>>,
    acts: Vec<Vec<f32>>,
    heads: Vec<Vec<f32>>,
    pub out: Vec<f32>,
    d_out: Vec<f32>,
    d_in: Vec<f32>,
    d_act: Vec<f32>,
    turned: Vec<f32>,
}

impl Memory {
    pub fn new() -> Self {
        Memory {
            inputs: vec![vec![]; 22],
            acts: vec![vec![]; 20],
            heads: vec![vec![]; 4],
            out: vec![],
            d_out: vec![],
            d_in: vec![],
            d_act: vec![],
            turned: vec![],
        }
    }
}

/// Error-to-signal ratio, the number NAM itself reports (0 = identical, 1 = nothing alike).
pub fn esr(got: &[f32], want: &[f32]) -> f32 {
    let (mut e, mut s) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        e += ((g - w) as f64).powi(2);
        s += (*w as f64).powi(2);
    }
    if s > 0.0 { (e / s) as f32 } else { 0.0 }
}

pub struct Plan {
    pub steps: usize,
    pub batch: usize,
    pub stretch: usize,
    pub rate: f32,
    pub last_rate: f32,
    pub threads: usize,
    pub seed: u64,
}

impl Plan {
    pub fn new(steps: usize) -> Self {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        Plan { steps, batch: 16, stretch: 8192, rate: 0.004, last_rate: 0.00004, threads, seed: 1 }
    }
}

impl Plan {
    /// Whether the result is measured after this step.
    pub fn measures(&self, step: usize) -> bool {
        (step + 1) % (self.steps / 24).max(1) == 0 || step + 1 == self.steps
    }

    /// Adam's numbers for one step: a short warm-up, then a rate that eases down to almost nothing.
    pub fn rate(&self, step: usize) -> [f32; 3] {
        let done = step as f32 / self.steps as f32;
        let ease = 0.5 + 0.5 * (std::f32::consts::PI * done).cos();
        let rate = (self.last_rate + (self.rate - self.last_rate) * ease) * ((step + 1) as f32 / 50.0).min(1.0);
        let n = (step + 1) as i32;
        [rate, 1.0 - 0.9f32.powi(n), 1.0 - 0.999f32.powi(n)]
    }
}

pub struct Report {
    pub step: usize,
    pub error: f32,
}

/// The best weights, the output gain and the measured error. None if stopped.
pub type Learned = Option<(Vec<f32>, f32, f32)>;

/// Everything the processor and the graphics card have to agree on before learning.
pub struct Lesson {
    /// The starting weights.
    pub w: Vec<f32>,
    /// The input, with silence before it.
    pub padded: Vec<f32>,
    /// The target at a comfortable level.
    pub y: Vec<f32>,
    /// Puts the real level back when saving.
    pub gain: f32,
    pub scale: f32,
    rng: Rng,
}

impl Lesson {
    pub fn new(shape: &Shape, x: &[f32], y: &[f32], plan: &Plan) -> Self {
        let mut rng = Rng::new(plan.seed);
        let w = shape.start(&mut rng);
        let power = (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / y.len() as f64) as f32;
        let level = 10f32.powf(-18.0 / 20.0);
        let gain = (power.sqrt() / level).max(1e-9);
        let mut padded = vec![0.0; FIELD];
        padded.extend_from_slice(x);
        Lesson {
            w,
            padded,
            y: y.iter().map(|v| v / gain).collect(),
            gain,
            scale: 1.0 / (level * level * (plan.batch * plan.stretch) as f32),
            rng,
        }
    }

    /// Where the stretches heard in the next step begin.
    pub fn picks(&mut self, plan: &Plan) -> Vec<usize> {
        (0..plan.batch).map(|_| self.rng.below(self.y.len() - plan.stretch + 1)).collect()
    }

    pub fn measure(&self, shape: &Shape, w: &[f32], test: (&[f32], &[f32]), threads: usize) -> f32 {
        let got: Vec<f32> = shape.play(w, test.0, threads).iter().map(|v| v * self.gain).collect();
        esr(&got, test.1)
    }
}

/// Works out gradients on the processor. Kept between steps: asking the system for this much
/// memory every time is slow.
pub struct Slope {
    spaces: Vec<(Memory, Vec<f32>)>,
    pub g: Vec<f32>,
}

impl Slope {
    pub fn new(shape: &Shape, plan: &Plan) -> Self {
        let one = || (Memory::new(), vec![0.0f32; shape.count]);
        Slope { spaces: (0..plan.threads.min(plan.batch)).map(|_| one()).collect(), g: vec![0.0; shape.count] }
    }

    pub fn find(&mut self, shape: &Shape, lesson: &Lesson, w: &[f32], picks: &[usize], plan: &Plan) {
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for (m, g) in &mut self.spaces {
                let next = &next;
                s.spawn(move || {
                    g.fill(0.0);
                    while let Some(&at) = picks.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let x = &lesson.padded[at..at + FIELD + plan.stretch];
                        shape.error(w, x, &lesson.y[at..at + plan.stretch], lesson.scale, m, g);
                    }
                });
            }
        });
        self.g.fill(0.0);
        for (_, part) in &self.spaces {
            add(part, &mut self.g);
        }
    }
}

/// Teaches the network to turn `x` into `y`, on the processor. `test` is a separate pair used
/// only to measure.
pub fn train(
    shape: &Shape,
    x: &[f32],
    y: &[f32],
    test: (&[f32], &[f32]),
    plan: &Plan,
    mut tell: impl FnMut(&Report) -> bool,
) -> Learned {
    let mut lesson = Lesson::new(shape, x, y, plan);
    let mut w = lesson.w.clone();
    let (mut m1, mut m2) = (vec![0.0f32; shape.count], vec![0.0f32; shape.count]);
    let mut best = (w.clone(), f32::INFINITY);
    let mut slope = Slope::new(shape, plan);
    for step in 0..plan.steps {
        let picks = lesson.picks(plan);
        slope.find(shape, &lesson, &w, &picks, plan);
        let [rate, c1, c2] = plan.rate(step);
        for (i, g) in slope.g.iter().enumerate() {
            m1[i] = 0.9 * m1[i] + 0.1 * g;
            m2[i] = 0.999 * m2[i] + 0.001 * g * g;
            w[i] -= rate * (m1[i] / c1) / ((m2[i] / c2).sqrt() + 1e-8);
        }
        if plan.measures(step) {
            let e = lesson.measure(shape, &w, test, plan.threads);
            if e < best.1 {
                best = (w.clone(), e);
            }
        }
        if !tell(&Report { step: step + 1, error: best.1 }) {
            return None;
        }
    }
    best.1.is_finite().then_some((best.0, lesson.gain, best.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn speed() {
        let shape = Shape::standard();
        let mut rng = Rng::new(5);
        let x: Vec<f32> = (0..480000).map(|_| rng.gauss() * 0.2).collect();
        let y: Vec<f32> = x.iter().map(|v| (v * 4.0).tanh() * 0.3).collect();
        let t = std::time::Instant::now();
        let r = train(&shape, &x, &y, (&x[..48000], &y[..48000]), &Plan::new(200), |_| true).unwrap();
        println!("{:?} per step, error {}", t.elapsed() / 200, r.2);
    }

    /// Needs a small program built around the official NAM engine (NAM_ENGINE):
    /// it plays a .nam file over raw samples. Both have to give the same sound.
    #[test]
    #[ignore]
    fn official_engine_agrees() {
        let shape = Shape::standard();
        let mut rng = Rng::new(11);
        let w = shape.start(&mut rng);
        let x: Vec<f32> = (0..96000).map(|_| rng.gauss() * 0.2).collect();
        let dir = std::env::temp_dir().join("captura-engine");
        std::fs::create_dir_all(&dir).unwrap();
        let (nam, i, o) = (dir.join("m.nam"), dir.join("i"), dir.join("o"));
        std::fs::write(&nam, shape.nam(&w, 1.7, 48000.0, json!({"loudness": -18.0})).to_string()).unwrap();
        crate::host::write_f32(&i, &x).unwrap();
        let ok = std::process::Command::new(std::env::var("NAM_ENGINE").unwrap()).args([&nam, &i, &o]).status().unwrap();
        assert!(ok.success());
        let theirs = crate::host::read_f32(&o).unwrap();
        let ours: Vec<f32> = shape.play(&w, &x, 4).iter().map(|v| v * 1.7).collect();
        let e = esr(&ours[FIELD..], &theirs[FIELD..]);
        println!("difference {e:e}, level {}", theirs.iter().fold(0.0f32, |a, v| a.max(v.abs())));
        assert!(e < 1e-6);
    }

    #[test]
    fn standard_size() {
        assert_eq!(Shape::standard().count + 1, 13802);
    }

    /// The gradient has to agree with nudging weights by hand.
    #[test]
    fn gradient_is_right() {
        let shape = Shape::standard();
        let mut rng = Rng::new(5);
        let w = shape.start(&mut rng);
        let x: Vec<f32> = (0..FIELD + 300).map(|_| rng.gauss() * 0.3).collect();
        let y: Vec<f32> = (0..300).map(|_| rng.gauss() * 0.1).collect();
        let mut m = Memory::new();
        let mut g = vec![0.0; shape.count];
        shape.error(&w, &x, &y, 1.0, &mut m, &mut g);
        let mut junk = vec![0.0; shape.count];
        // One random direction inside every block of weights.
        let (mut at, mut worst) = (0, 0.0f64);
        while at < shape.count {
            let end = (at + 97).min(shape.count);
            let dir: Vec<f32> = (at..end).map(|_| rng.gauss()).collect();
            let h = 1e-2;
            let mut nudge = |s: f32| {
                let mut w = w.clone();
                dir.iter().enumerate().for_each(|(i, d)| w[at + i] += s * h * d);
                shape.error(&w, &x, &y, 1.0, &mut m, &mut junk)
            };
            let by_hand = (nudge(1.0) - nudge(-1.0)) / (2.0 * h as f64);
            let ours: f64 = dir.iter().enumerate().map(|(i, d)| (g[at + i] * d) as f64).sum();
            let off = (by_hand - ours).abs();
            worst = worst.max(off / ours.abs().max(0.05));
            at = end;
        }
        println!("largest difference {worst}");
        assert!(worst < 0.03);
    }
}
