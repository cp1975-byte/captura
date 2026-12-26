//! The same learning as `net::train`, on the graphics card. Every job checks the card's answers
//! against the processor's, and the processor takes over whenever the card can't do the work.

use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use wgpu::*;

use crate::net::*;

const BATCH: usize = 16;
const STRETCH: usize = 8192;
/// Samples heard per stretch, and the room each stretch takes (a little more, so it splits evenly).
const END: usize = FIELD + STRETCH;
const STRIDE: usize = 12288;
/// Spare room before and after everything, so no step ever looks outside.
const PAD: usize = 1024;
/// Stretches worked on at once. All 16 would be too much for the card's fast memory, which is slower.
const PART: usize = 4;
const FRAMES: usize = 2 * PAD + PART * STRIDE;
/// Gradients are first added up in chunks of this many samples.
const CHUNK: usize = 128;
const CHUNKS: usize = BATCH * STRIDE / CHUNK;
/// How long the card may work without a pause. Short, so the screen stays smooth.
const TURN: f32 = 0.025;

pub struct Gpu {
    device: Device,
    queue: Queue,
    pub name: String,
    /// The first thing that went wrong, if anything did.
    fault: Arc<Mutex<Option<String>>>,
    pipes: Pipes,
}

/// One small program. The number is how many groups of 4 values it writes per sample.
struct Pipe(ComputePipeline, usize);

/// Programs that come in two sizes: for the first stack (16 channels) and the second (8).
struct Pipes {
    gather: Pipe,
    first: Pipe,
    act: [Pipe; 2],
    out: [Pipe; 2],
    narrow: Pipe,
    err: Pipe,
    dhead: Pipe,
    dz: [Pipe; 2],
    din: [Pipe; 2],
    widen: Pipe,
    grad: [Pipe; 2],
    outer: Pipe,
    single: [Pipe; 2],
    adam: Pipe,
    tick: Pipe,
}

/// Every weight matrix is read as 4x4 pieces: `i` of the inputs, `o` of the outputs.
fn pieces(name: &str, base: &str, ins: usize, i_first: bool) -> String {
    (0..ins)
        .map(|n| {
            let (i, o) = if i_first { (format!("{n}u"), "g".to_string()) } else { ("g".to_string(), format!("{n}u")) };
            format!("let {name}{n} = piece({base}, {i}, {o});\n")
        })
        .collect()
}

fn sum(n: usize, f: impl Fn(usize) -> String) -> String {
    (0..n).map(f).collect::<Vec<_>>().join(" + ")
}

/// A program that works through samples, 8 at a time. `go`: groups of 4 channels
/// that come out of its matrices; `g`: groups written per sample.
fn frames(go: usize, g: usize, once: &str, each: &str) -> String {
    format!(
        "fn piece(base: u32, i: u32, o: u32) -> mat4x4f {{
            let k = base + 4u * i * {go}u + o;
            return mat4x4f(W[k], W[k + {go}u], W[k + {}u], W[k + {}u]);
        }}
        @compute @workgroup_size(64)
        fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {{
            let g = lid % {g}u;
            let t0 = p.start + (wid.x * {}u + lid / {g}u) * 8u;
            let f0 = {PAD}u + wid.y * {STRIDE}u + t0;
            {once}
            for (var k = 0u; k < 8u; k++) {{
                let t = t0 + k;
                let f = f0 + k;
                {each}
            }}
        }}",
        2 * go,
        3 * go,
        64 / g,
    )
}

/// A program that adds up gradients over one chunk of samples.
fn chunks(blocks: usize, before: &str, each: &str, after: &str) -> String {
    format!(
        "@compute @workgroup_size(64)
        fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {{
            let block = lid % {blocks}u;
            let chunk = wid.x * {}u + lid / {blocks}u;
            let c0 = chunk % {}u * {CHUNK}u;
            let f0 = {PAD}u + chunk / {}u * {STRIDE}u;
            {before}
            for (var t = max(c0, p.lo); t < min(c0 + {CHUNK}u, {END}u); t++) {{
                let f = f0 + t;
                {each}
            }}
            {after}
        }}
        fn put(at: u32, chunk: u32, v: vec4f) {{ PARTS[at * {CHUNKS}u + p.part * {}u + chunk] = v; }}",
        64 / blocks,
        STRIDE / CHUNK,
        STRIDE / CHUNK,
        CHUNKS / (BATCH / PART),
    )
}

impl Pipes {
    fn new(d: &Device, scale: f32, count: usize) -> Self {
        // `buffers`: "NAME" is only read, "+NAME" is written; ":f" and ":u" are plain numbers.
        let make = |buffers: &str, groups: usize, body: String| {
            let mut code = "struct P { start: u32, lo: u32, d: u32, flag: u32, a: u32, b: u32, part: u32, spare: u32 }\n".to_string();
            if body.contains("p.") {
                code += "@group(0) @binding(0) var<uniform> p: P;\n";
            }
            for (i, b) in buffers.split(' ').enumerate() {
                let (b, access) = b.strip_prefix('+').map_or((b, "read"), |b| (b, "read_write"));
                let (name, ty) = match b.split_once(':') {
                    Some((n, "f")) => (n, "f32"),
                    Some((n, _)) => (n, "u32"),
                    None => (b, "vec4f"),
                };
                code += &format!("@group(0) @binding({}) var<storage, {access}> {name}: array<{ty}>;\n", i + 1);
            }
            code += &body;
            let source = ShaderModuleDescriptor { label: None, source: ShaderSource::Wgsl(code.into()) };
            // SAFETY: PAD and the fixed sizes keep every index inside its buffer, and every loop ends.
            let module = unsafe { d.create_shader_module_trusted(source, ShaderRuntimeChecks::unchecked()) };
            Pipe(
                d.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                }),
                groups,
            )
        };
        let sized = |f: &dyn Fn(usize) -> Pipe| [f(4), f(2)];
        let treble = 2.0 * TREBLE_WEIGHT * scale;
        // Where a layer's other weights sit, counted from its first one.
        let bias = |g: usize| 12 * g * g;
        let mix = |g: usize| bias(g) + g;
        let one = |g: usize| mix(g) + g;
        let one_bias = |g: usize| one(g) + 4 * g * g;
        let conv = |g: usize, i_first: bool| -> String {
            (0..3).map(|j| pieces(["a", "b", "c"][j], &format!("p.a + {}u", j * 4 * g * g), g, i_first)).collect()
        };

        Pipes {
            gather: make(
                "PICKS:u STATE:u X:f Y:f +XB:f +TB:f",
                1,
                frames(1, 1, &format!("let pick = PICKS[STATE[0] * {BATCH}u + p.part * {PART}u + wid.y];"), &format!(
                    "XB[f] = select(0.0, X[min(pick + t, arrayLength(&X) - 1u)], t < {END}u);
                    TB[f] = select(0.0, Y[min(pick + max(t, {FIELD}u) - {FIELD}u, arrayLength(&Y) - 1u)], t >= {FIELD}u && t < {END}u);"
                ))
                .split_once("@compute")
                .map(|(_, b)| format!("@compute{b}"))
                .unwrap(),
            ),
            first: make("W XB:f +OUT", 4, frames(4, 4, "let w = W[p.a + g];", "OUT[f * 4u + g] = w * XB[f];")),
            act: sized(&|g| {
                let once = format!("{}let bias = W[p.a + {}u + g];\nlet mix = W[p.a + {}u + g];", conv(g, true), bias(g), mix(g));
                let each = format!(
                    "let i0 = (f - 2u * p.d) * {g}u; let i1 = (f - p.d) * {g}u; let i2 = f * {g}u;
                    let v = bias + mix * XB[f] + {};
                    ACT[i2 + g] = tanh(clamp(v, vec4f(-20.0), vec4f(20.0)));",
                    sum(g, |n| format!("a{n} * IN[i0 + {n}u] + b{n} * IN[i1 + {n}u] + c{n} * IN[i2 + {n}u]"))
                );
                make("W IN XB:f +ACT", g, frames(g, g, &once, &each))
            }),
            out: sized(&|g| {
                let once = format!("{}let bias = W[p.a + {}u + g];", pieces("m", &format!("p.a + {}u", one(g)), g, true), one_bias(g));
                let each = format!(
                    "let i = f * {g}u;
                    OUT[i + g] = IN[i + g] + bias + {};
                    let act = ACT[i + g];
                    SUM[i + g] = select(SUM[i + g] + act, act, p.flag == 1u);",
                    sum(g, |n| format!("m{n} * ACT[i + {n}u]"))
                );
                make("W IN ACT +OUT +SUM", g, frames(g, g, &once, &each))
            }),
            narrow: make(
                "W IN +OUT",
                2,
                frames(2, 2, &pieces("m", "p.a", 4, true), &format!("OUT[f * 2u + g] = {};", sum(4, |n| format!("m{n} * IN[f * 4u + {n}u]")))),
            ),
            err: make(
                "W SUM TB:f +E:f",
                1,
                frames(1, 1, "let a = W[p.a]; let b = W[p.a + 1u]; let bias = W[p.b].x;", &format!(
                    "E[f] = {HEAD_SCALE} * (dot(a, SUM[f * 2u]) + dot(b, SUM[f * 2u + 1u]) + bias) - TB[f];"
                )),
            ),
            dhead: make(
                "W E:f +DH:f +DSUM",
                1,
                frames(1, 1, "let a = W[p.a]; let b = W[p.a + 1u];", &format!(
                    "let e = E[f];
                    var dy = {} * e;
                    dy += select(0.0, {treble:e} * (e - {TREBLE} * E[f - 1u]), t > {FIELD}u);
                    dy -= select(0.0, {treble:e} * {TREBLE} * (E[f + 1u] - {TREBLE} * e), t + 1u < {END}u);
                    let dh = select(0.0, {HEAD_SCALE} * dy, t >= {FIELD}u && t < {END}u);
                    DH[f] = dh;
                    DSUM[f * 2u] = a * dh;
                    DSUM[f * 2u + 1u] = b * dh;",
                    format_args!("{:e}", 2.0 * scale)
                )),
            ),
            dz: sized(&|g| {
                let once = pieces("m", &format!("p.a + {}u", one(g)), g, false);
                let each = format!(
                    "let i = f * {g}u;
                    var v = select({}, vec4f(0.0), p.flag == 1u);
                    v += select(vec4f(0.0), DSUM[i + g], t >= {FIELD}u);
                    let act = ACT[i + g];
                    DZ[i + g] = v * (1.0 - act * act);",
                    sum(g, |n| format!("DOUT[i + {n}u] * m{n}"))
                );
                make("W DOUT DSUM ACT +DZ", g, frames(g, g, &once, &each))
            }),
            din: sized(&|g| {
                let each = format!(
                    "var v = select(vec4f(0.0), DOUT[f * {g}u + g], t >= p.lo && p.flag == 0u);
                    let i0 = (f + 2u * p.d) * {g}u; let i1 = (f + p.d) * {g}u; let i2 = f * {g}u;
                    v += select(vec4f(0.0), {}, t + 2u * p.d < {END}u);
                    v += select(vec4f(0.0), {}, t + p.d >= p.lo && t + p.d < {END}u);
                    v += select(vec4f(0.0), {}, t >= p.lo && t < {END}u);
                    DIN[i2 + g] = v;",
                    sum(g, |n| format!("DZ[i0 + {n}u] * a{n}")),
                    sum(g, |n| format!("DZ[i1 + {n}u] * b{n}")),
                    sum(g, |n| format!("DZ[i2 + {n}u] * c{n}")),
                );
                make("W DOUT DZ +DIN", g, frames(g, g, &conv(g, false), &each))
            }),
            widen: make(
                "W IN +OUT",
                4,
                frames(2, 4, &pieces("m", "p.a", 2, false), "OUT[f * 4u + g] = IN[f * 2u] * m0 + IN[f * 2u + 1u] * m1;"),
            ),
            // One layer's weights: the three parts of its convolution (kinds 0 to 2) and its mixer (3).
            grad: sized(&|g| {
                make(
                    "IN DZ ACT DOUT XB:f +PARTS",
                    g,
                    chunks(
                        g * g,
                        &format!(
                            "let i = block / {g}u; let o = block % {g}u; let kind = wid.z;
                            let back = (2u - min(kind, 2u)) * p.d;
                            var m = mat4x4f(); var extra = vec4f();"
                        ),
                        &format!(
                            "if (kind < 3u) {{
                                let v = IN[(f - back) * {g}u + i];
                                let z = DZ[f * {g}u + o];
                                m += mat4x4f(z * v.x, z * v.y, z * v.z, z * v.w);
                                extra += z * select(1.0, XB[f], kind == 1u);
                            }} else if (p.flag == 0u) {{
                                let v = ACT[f * {g}u + i];
                                let z = DOUT[f * {g}u + o];
                                m += mat4x4f(z * v.x, z * v.y, z * v.z, z * v.w);
                                extra += z;
                            }}"
                        ),
                        &format!(
                            "let at = p.a + select(kind * {}u, {}u, kind == 3u) + 4u * i * {g}u + o;
                            for (var r = 0u; r < 4u; r++) {{ put(at + r * {g}u, chunk, m[r]); }}
                            if (i == 0u) {{
                                if (kind == 0u) {{ put(p.a + {}u + o, chunk, extra); }}
                                if (kind == 1u) {{ put(p.a + {}u + o, chunk, extra); }}
                                if (kind == 3u) {{ put(p.a + {}u + o, chunk, extra); }}
                            }}",
                            4 * g * g,
                            one(g),
                            bias(g),
                            mix(g),
                            one_bias(g)
                        ),
                    ),
                )
            }),
            // The matrices between the stacks.
            outer: make(
                "IN D +PARTS",
                0,
                chunks(
                    8,
                    "let i = block / 2u; let o = block % 2u; var m = mat4x4f();",
                    "let v = IN[f * 4u + i]; let z = D[f * 2u + o];
                    m += mat4x4f(z * v.x, z * v.y, z * v.z, z * v.w);",
                    "for (var r = 0u; r < 4u; r++) { put(p.a + (4u * i + r) * 2u + o, chunk, m[r]); }",
                ),
            ),
            // Weights between many channels and a single one.
            single: sized(&|g| {
                make(
                    "MANY ONE:f +PARTS",
                    0,
                    chunks(
                        g,
                        "var m = vec4f(); var bias = 0.0;",
                        &format!("m += MANY[f * {g}u + block] * ONE[f]; bias += ONE[f];"),
                        "put(p.a + block, chunk, m);
                        if (block == 0u && p.flag == 1u) { put(p.b, chunk, vec4f(bias, 0.0, 0.0, 0.0)); }",
                    ),
                )
            }),
            adam: make(
                "PARTS RATES STATE:u +W +M1 +M2 +G",
                0,
                format!(
                    "@compute @workgroup_size(64)
                    fn main(@builtin(global_invocation_id) id: vec3u) {{
                        let i = id.x;
                        if (i >= {count}u) {{ return; }}
                        var g = vec4f();
                        for (var c = 0u; c < {CHUNKS}u; c++) {{ g += PARTS[i * {CHUNKS}u + c]; }}
                        G[i] = g;
                        let r = RATES[STATE[0]];
                        let m1 = 0.9 * M1[i] + 0.1 * g;
                        let m2 = 0.999 * M2[i] + 0.001 * g * g;
                        M1[i] = m1;
                        M2[i] = m2;
                        W[i] -= r.x * (m1 / r.y) / (sqrt(m2 / r.z) + 1e-8);
                    }}"
                ),
            ),
            tick: make("+STATE:u", 0, "@compute @workgroup_size(1) fn main() { STATE[0] += 1u; }".into()),
        }
    }
}

/// One thing the card does, ready to be repeated every step.
struct Op<'a> {
    pipe: &'a Pipe,
    group: BindGroup,
    size: [u32; 3],
}

/// Where to begin, how far back, which weights.
#[derive(Clone, Copy, Default)]
struct At {
    /// The first sample that has to be written.
    from: usize,
    lo: usize,
    d: usize,
    flag: bool,
    a: usize,
    b: usize,
    /// Which of the parts of the batch.
    part: usize,
}

struct Job<'a> {
    gpu: &'a Gpu,
    ops: Vec<Op<'a>>,
    w: Buffer,
    g: Buffer,
    copy: Buffer,
}

impl Gpu {
    /// Finds a separate graphics card. The small one inside the processor is no faster than the
    /// processor itself, so it isn't used.
    pub fn open() -> Result<Self, String> {
        let mut about = InstanceDescriptor::new_without_display_handle();
        about.backends = Backends::VULKAN;
        about.flags = InstanceFlags::empty();
        let all = pollster::block_on(Instance::new(about).enumerate_adapters(Backends::VULKAN));
        let card = all.into_iter().find(|a| a.get_info().device_type == DeviceType::DiscreteGpu).ok_or("no graphics card")?;
        let name = card.get_info().name;
        let (device, queue) = pollster::block_on(card.request_device(&DeviceDescriptor::default())).map_err(|e| e.to_string())?;
        let fault = Arc::new(Mutex::new(None));
        let note = |fault: &Arc<Mutex<Option<String>>>, e: String| {
            fault.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
        };
        let f = fault.clone();
        device.on_uncaptured_error(Arc::new(move |e: Error| note(&f, e.to_string())));
        let f = fault.clone();
        device.set_device_lost_callback(move |_, e| note(&f, format!("lost: {e}")));
        let level = 10f32.powf(-18.0 / 20.0);
        let scale = 1.0 / (level * level * (BATCH * STRETCH) as f32);
        let pipes = Pipes::new(&device, scale, Shape::standard().count.div_ceil(4));
        let gpu = Gpu { device, queue, name, fault, pipes };
        gpu.fine()?;
        Ok(gpu)
    }

    fn fine(&self) -> Result<(), String> {
        self.fault.lock().unwrap_or_else(|e| e.into_inner()).clone().map_or(Ok(()), Err)
    }

    fn room(&self, bytes: usize) -> Buffer {
        self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: bytes as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn filled(&self, data: &[u8]) -> Buffer {
        let b = self.room(data.len());
        self.queue.write_buffer(&b, 0, data);
        b
    }

    fn job(&self, shape: &Shape, lesson: &Lesson, picks: &[usize], plan: &Plan) -> Job<'_> {
        let picks: Vec<u32> = picks.iter().map(|&p| p as u32).collect();
        let rates: Vec<[f32; 4]> = (0..plan.steps).map(|s| plan.rate(s)).map(|[a, b, c]| [a, b, c, 0.0]).collect();
        let mut w = lesson.w.clone();
        let count = w.len().div_ceil(4);
        w.resize(count * 4, 0.0);

        let samples = || self.room(FRAMES * 4);
        let wide = |g: usize| self.room(FRAMES * 16 * g);
        let weights = || self.room(count * 16);
        let (x, y) = (self.filled(bytemuck::cast_slice(&lesson.padded)), self.filled(bytemuck::cast_slice(&lesson.y)));
        let (picks, rates) = (self.filled(bytemuck::cast_slice(&picks)), self.filled(bytemuck::cast_slice(&rates)));
        let state = self.filled(&[0; 4]);
        let w = self.filled(bytemuck::cast_slice(&w));
        let (m1, m2, g) = (weights(), weights(), weights());
        let parts = self.room(count * CHUNKS * 16);
        let (xb, tb, e, dh) = (samples(), samples(), samples(), samples());
        let groups = [4, 2];
        let inputs = groups.map(|g| (0..11).map(|_| wide(g)).collect::<Vec<_>>());
        let acts = groups.map(|g| (0..10).map(|_| wide(g)).collect::<Vec<_>>());
        let [sums, dsums, dz, da, db] = [(); 5].map(|_| groups.map(wide));

        let mut ops = vec![];
        let mut add = |pipe, at: At, buffers: &[&Buffer], size: [usize; 3]| ops.push(self.op(pipe, at, buffers, size));
        // Programs that work through samples only start where there is something to do.
        let over = |pipe: &Pipe, from: usize| {
            let whole = 8 * 64 / pipe.1.max(1);
            (from / whole * whole, [(STRIDE - from / whole * whole) / whole, PART, 1])
        };
        macro_rules! run {
            ($pipe:expr, $at:expr, $($b:expr),+) => {{
                let (pipe, mut at): (&Pipe, At) = ($pipe, $at);
                let (from, size) = over(pipe, at.from);
                at.from = from;
                add(pipe, at, &[$($b),+], size)
            }};
        }
        let p = &self.pipes;
        let k = |r: &std::ops::Range<usize>| r.start / 4;
        let begins = |s: usize| s * REACH;

        let chunks = CHUNKS / (BATCH / PART);
        for part in 0..BATCH / PART {
            let none = At { part, ..At::default() };
            run!(&p.gather, none, &picks, &state, &x, &y, &xb, &tb);
            run!(&p.first, At { a: k(&shape.stacks[0].rechannel), ..none }, &w, &xb, &inputs[0][0]);
            for (s, stack) in shape.stacks.iter().enumerate() {
                let mut from = begins(s);
                if s == 1 {
                    run!(&p.narrow, At { from: FIELD, a: k(&shape.stacks[0].head_w), ..none }, &w, &sums[0], &sums[1]);
                    run!(&p.narrow, At { from, a: k(&stack.rechannel), ..none }, &w, &inputs[0][10], &inputs[1][0]);
                }
                for (i, l) in stack.layers.iter().enumerate() {
                    from += 2 * l.dilation;
                    let at = At { from, lo: from, d: l.dilation, flag: s == 0 && i == 0, a: k(&l.conv[0]), b: 0, part };
                    run!(&p.act[s], at, &w, &inputs[s][i], &xb, &acts[s][i]);
                    run!(&p.out[s], at, &w, &inputs[s][i], &acts[s][i], &inputs[s][i + 1], &sums[s]);
                }
            }
            let last = &shape.stacks[1];
            let head = At { from: FIELD, lo: FIELD, a: k(&last.head_w), b: k(last.head_bias.as_ref().unwrap()), flag: true, d: 0, part };
            run!(&p.err, head, &w, &sums[1], &tb, &e);
            run!(&p.dhead, head, &w, &e, &dh, &dsums[1]);
            add(&p.single[1], head, &[&sums[1], &dh, &parts], [chunks * 2 / 64, 1, 1]);

            // What the layer after says about its input; the two take turns.
            let (mut now, mut next) = (&da, &db);
            for (s, stack) in shape.stacks.iter().enumerate().rev() {
                let g = groups[s];
                let mut from = FIELD - (1 - s) * REACH;
                for (i, l) in stack.layers.iter().enumerate().rev() {
                    let at = At { from, lo: from, d: l.dilation, flag: s == 1 && i == 9, a: k(&l.conv[0]), b: 0, part };
                    run!(&p.dz[s], at, &w, &now[s], &dsums[s], &acts[s][i], &dz[s]);
                    add(&p.grad[s], at, &[&inputs[s][i], &dz[s], &acts[s][i], &now[s], &xb, &parts], [chunks * g * g / 64, 1, 4]);
                    from -= 2 * l.dilation;
                    run!(&p.din[s], At { from, ..at }, &w, &now[s], &dz[s], &next[s]);
                    std::mem::swap(&mut now, &mut next);
                }
                if s == 1 {
                    let (h, r) = (k(&shape.stacks[0].head_w), k(&stack.rechannel));
                    add(&p.outer, At { lo: FIELD, a: h, ..none }, &[&sums[0], &dsums[1], &parts], [chunks * 8 / 64, 1, 1]);
                    add(&p.outer, At { lo: from, a: r, ..none }, &[&inputs[0][10], &now[1], &parts], [chunks * 8 / 64, 1, 1]);
                    run!(&p.widen, At { from: FIELD, a: h, ..none }, &w, &dsums[1], &dsums[0]);
                    run!(&p.widen, At { from, a: r, ..none }, &w, &now[1], &now[0]);
                } else {
                    add(&p.single[0], At { a: k(&stack.rechannel), ..none }, &[&now[0], &xb, &parts], [chunks * 4 / 64, 1, 1]);
                }
            }
        }
        add(&p.adam, At::default(), &[&parts, &rates, &state, &w, &m1, &m2, &g], [count.div_ceil(64), 1, 1]);
        add(&p.tick, At::default(), &[&state], [1, 1, 1]);
        let copy = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: (count * 16) as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Job { gpu: self, ops, w, g, copy }
    }

    fn op<'a>(&self, pipe: &'a Pipe, at: At, buffers: &[&Buffer], size: [usize; 3]) -> Op<'a> {
        let numbers = [at.from, at.lo, at.d, at.flag as usize, at.a, at.b, at.part, 0].map(|v| v as u32);
        // The programs without numbers are the ones that aren't told where they are.
        let bare = std::ptr::eq(pipe, &self.pipes.adam) || std::ptr::eq(pipe, &self.pipes.tick);
        let uniform = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 32,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&numbers));
        let own = (!bare).then(|| BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() });
        let rest = buffers.iter().enumerate().map(|(i, b)| BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() });
        let entries: Vec<_> = own.into_iter().chain(rest).collect();
        let layout = pipe.0.get_bind_group_layout(0);
        let group = self.device.create_bind_group(&BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
        Op { pipe, group, size: size.map(|v| v as u32) }
    }
}

impl Job<'_> {
    /// Does `steps` steps and waits for them. `read` gives back the weights or the gradient.
    fn go(&self, steps: usize, read: Option<&Buffer>) -> Result<Vec<f32>, String> {
        let mut list = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = list.begin_compute_pass(&Default::default());
            for _ in 0..steps {
                for op in &self.ops {
                    pass.set_pipeline(&op.pipe.0);
                    pass.set_bind_group(0, &op.group, &[]);
                    pass.dispatch_workgroups(op.size[0], op.size[1], op.size[2]);
                }
            }
        }
        if let Some(b) = read {
            list.copy_buffer_to_buffer(b, 0, &self.copy, 0, self.copy.size());
        }
        self.gpu.queue.submit([list.finish()]);
        let (said, heard) = mpsc::channel();
        if read.is_some() {
            self.copy.map_async(MapMode::Read, .., move |r| _ = said.send(r.is_ok()));
        }
        let wait = PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(10)) };
        self.gpu.device.poll(wait).map_err(|e| e.to_string())?;
        self.gpu.fine()?;
        if read.is_none() {
            return Ok(vec![]);
        }
        if heard.try_recv() != Ok(true) {
            return Err("no answer".into());
        }
        let v = bytemuck::pod_collect_to_vec(&self.copy.get_mapped_range(..).map_err(|e| e.to_string())?[..]);
        self.copy.unmap();
        Ok(v)
    }
}

/// How far apart two lists are, compared with their size.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    esr(a, b).sqrt()
}

/// `net::train` on the card. An error means the processor has to do it.
fn train(gpu: &Gpu, shape: &Shape, x: &[f32], y: &[f32], test: (&[f32], &[f32]), plan: &Plan, mut tell: impl FnMut(&Report) -> bool) -> Result<Learned, String> {
    if (plan.batch, plan.stretch) != (BATCH, STRETCH) {
        return Err("another plan".into());
    }
    gpu.fine()?;
    let mut lesson = Lesson::new(shape, x, y, plan);
    let picks: Vec<usize> = (0..plan.steps).flat_map(|_| lesson.picks(plan)).collect();
    let job = gpu.job(shape, &lesson, &picks, plan);

    // The first step is done twice, and both have to say the same.
    let mut slope = Slope::new(shape, plan);
    let begin = Instant::now();
    slope.find(shape, &lesson, &lesson.w, &picks[..BATCH], plan);
    let by_processor = begin.elapsed().as_secs_f32();
    let theirs = job.go(1, Some(&job.g))?;
    let off = apart(&theirs[..shape.count], &slope.g);
    if !(off < 0.01) {
        return Err(format!("wrong answer ({off})"));
    }
    drop(slope);

    let lesson = &lesson;
    std::thread::scope(|s| {
        // Measuring happens on the processor, while the card carries on.
        let (give, take) = mpsc::channel::<Vec<f32>>();
        let (found, results) = mpsc::channel();
        let threads = plan.threads.saturating_sub(2).max(1);
        s.spawn(move || {
            for w in take {
                let e = lesson.measure(shape, &w, test, threads);
                if found.send((w, e)).is_err() {
                    break;
                }
            }
        });
        let mut best = (vec![], f32::INFINITY);
        let mut step = 1;
        let mut pace = by_processor;
        while step < plan.steps {
            let most = ((TURN / pace) as usize).clamp(1, 50);
            let n = (1..=most).find(|n| plan.measures(step + n - 1) || step + n == plan.steps).unwrap_or(most);
            let measured = plan.measures(step + n - 1);
            let begin = Instant::now();
            let w = job.go(n, measured.then_some(&job.w))?;
            let took = begin.elapsed().as_secs_f32() / n as f32;
            pace = if step == 1 { took } else { pace * 0.8 + took * 0.2 };
            step += n;
            if step > 40 && pace > by_processor {
                return Err("slower than the processor".into());
            }
            if measured {
                _ = give.send(w[..shape.count].to_vec());
            }
            for (w, e) in results.try_iter() {
                if e < best.1 {
                    best = (w, e);
                }
            }
            if !tell(&Report { step, error: best.1 }) {
                return Ok(None);
            }
        }
        drop(give);
        for (w, e) in results {
            if e < best.1 {
                best = (w, e);
            }
        }
        if !best.1.is_finite() {
            return Err("nothing learned".into());
        }
        tell(&Report { step, error: best.1 });
        Ok(Some((best.0, lesson.gain, best.1)))
    })
}

/// Whoever does the learning: the graphics card when there is a good one, the processor otherwise.
pub struct Teacher {
    gpu: Option<Gpu>,
    name: Option<String>,
    /// The card gets a few chances: waking the computer up can make it fail once.
    chances: u32,
}

impl Teacher {
    pub fn new() -> Self {
        let gpu = Gpu::open().map_err(|e| eprintln!("processor only: {e}")).ok();
        Teacher { chances: if gpu.is_some() { 3 } else { 0 }, name: gpu.as_ref().map(|g| g.name.clone()), gpu }
    }

    pub fn processor() -> Self {
        Teacher { gpu: None, name: None, chances: 0 }
    }

    /// The card's name. None when the processor does the work.
    pub fn card(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Lets the card sleep until the next `ready`, so a laptop doesn't waste battery on it.
    pub fn rest(&mut self) {
        self.gpu = None;
    }

    /// Makes sure the card is ready, after a rest or a failure.
    pub fn ready(&mut self) {
        if self.gpu.is_none() && self.chances > 0 {
            self.gpu = Gpu::open().ok();
            self.name = self.gpu.as_ref().map(|g| g.name.clone());
        }
    }

    pub fn train(&mut self, shape: &Shape, x: &[f32], y: &[f32], test: (&[f32], &[f32]), plan: &Plan, mut tell: impl FnMut(&Report) -> bool) -> Learned {
        if let Some(gpu) = &self.gpu {
            match train(gpu, shape, x, y, test, plan, &mut tell) {
                Ok(done) => return done,
                Err(e) => {
                    eprintln!("the processor takes over: {e}");
                    (self.gpu, self.name) = (None, None);
                    self.chances -= 1;
                }
            }
        }
        crate::net::train(shape, x, y, test, plan, tell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Rng;

    fn sound(n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Rng::new(5);
        let x: Vec<f32> = (0..n).map(|_| rng.gauss() * 0.2).collect();
        let y = x.iter().map(|v| (v * 4.0).tanh() * 0.3).collect();
        (x, y)
    }

    /// Every block of weights gets the same gradient from the card and from the processor.
    #[test]
    fn card_agrees() {
        let Ok(gpu) = Gpu::open() else { return println!("no card here") };
        let (shape, plan) = (Shape::standard(), Plan::new(20));
        let (x, y) = sound(48000);
        let mut lesson = Lesson::new(&shape, &x, &y, &plan);
        let mut picks = lesson.picks(&plan);
        picks[0] = 0;
        picks[1] = y.len() - plan.stretch;
        let job = gpu.job(&shape, &lesson, &picks, &plan);
        let theirs = job.go(1, Some(&job.g)).unwrap();
        let mut ours = Slope::new(&shape, &plan);
        ours.find(&shape, &lesson, &lesson.w, &picks, &plan);
        let mut worst = 0.0f32;
        for (s, stack) in shape.stacks.iter().enumerate() {
            let mut blocks = vec![("rechannel", 0, stack.rechannel.clone()), ("head", 0, stack.head_w.clone())];
            blocks.extend(stack.head_bias.clone().map(|b| ("head bias", 0, b)));
            for (i, l) in stack.layers.iter().enumerate() {
                blocks.extend(l.conv.iter().map(|c| ("conv", i, c.clone())));
                blocks.extend([("conv bias", i, l.conv_bias.clone()), ("mix", i, l.mix.clone())]);
                if s == 0 || i < 9 {
                    blocks.extend([("one", i, l.one.clone()), ("one bias", i, l.one_bias.clone())]);
                }
            }
            for (name, i, r) in blocks {
                let off = apart(&theirs[r.clone()], &ours.g[r]);
                if !(off < 0.002) {
                    println!("stack {s} layer {i} {name}: {off}");
                }
                worst = if off.is_nan() { f32::NAN } else { worst.max(off) };
            }
        }
        println!("{}: largest difference {worst}", gpu.name);
        assert!(worst < 0.002);
    }

    /// A card that breaks down in the middle doesn't stop the job: the processor finishes it.
    #[test]
    fn processor_takes_over() {
        let mut teacher = Teacher::new();
        let Some(gpu) = &teacher.gpu else { return println!("no card here") };
        let fault = gpu.fault.clone();
        let (x, y) = sound(48000);
        let mut reports = 0;
        let done = teacher.train(&Shape::standard(), &x, &y, (&x[..24000], &y[..24000]), &Plan::new(20), |_| {
            reports += 1;
            fault.lock().unwrap().get_or_insert("pulled out".into());
            true
        });
        assert!(done.unwrap().2.is_finite());
        assert!(reports > 1 && teacher.card().is_none());
        teacher.ready();
        assert!(teacher.card().is_some());
    }

    #[test]
    #[ignore]
    fn card_speed() {
        let gpu = Gpu::open().unwrap();
        let (x, y) = sound(480000);
        let t = Instant::now();
        let r = train(&gpu, &Shape::standard(), &x, &y, (&x[..48000], &y[..48000]), &Plan::new(1000), |_| true).unwrap().unwrap();
        println!("{:?} per step, error {}", t.elapsed() / 1000, r.2);
    }
}
