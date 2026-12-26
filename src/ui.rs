//! The window.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Layout, Margin, Rect, RichText, Sense, Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};

use crate::convert::nth_name;
use crate::library::{self, Preset};
use crate::signal;
use crate::work::{Job, Live, Lost, PROCESSOR_PACE, Source, State, Work};

const PAGE: Color32 = Color32::from_rgb(0xDD, 0xE3, 0xDF);
const LIST: Color32 = Color32::from_rgb(0xD1, 0xD9, 0xD4);
const SHEET: Color32 = Color32::from_rgb(0xF4, 0xF6, 0xF4);
const INK: Color32 = Color32::from_rgb(0x16, 0x21, 0x1D);
const SOFT: Color32 = Color32::from_rgb(0x4A, 0x5A, 0x53);
const LINE: Color32 = Color32::from_rgb(0xB4, 0xC0, 0xB9);
const HOT: Color32 = Color32::from_rgb(0xC9, 0x38, 0x19);
const HOT_DARK: Color32 = Color32::from_rgb(0xA8, 0x2C, 0x12);

const ROW: f32 = 44.0;
/// How many waiting conversions are shown.
const WAITING: usize = 4;
/// (name, learning steps)
const QUALITY: [(&str, usize); 3] = [("Rápida", 800), ("Normal", 2000), ("Máxima", 6000)];

const TXM: &str = "Só o próprio TONEX sabe ler um ficheiro .txm. Os passos estão ao fundo desta janela.";

#[derive(Default)]
struct Args {
    picture: Option<PathBuf>,
    frames: u32,
    start: bool,
    files: Vec<PathBuf>,
}

pub fn main(args: &[String]) {
    let mut a = Args { frames: 120, ..Default::default() };
    let mut it = args.iter();
    while let Some(v) = it.next() {
        match v.as_str() {
            "--screenshot" => a.picture = it.next().map(PathBuf::from),
            "--frames" => a.frames = it.next().and_then(|v| v.parse().ok()).unwrap_or(120),
            "--start" => a.start = true,
            v => a.files.push(v.into()),
        }
    }
    let mut viewport = egui::ViewportBuilder::default().with_title("Captura").with_inner_size([1120.0, 760.0]).with_min_inner_size([900.0, 600.0]);
    if a.picture.is_some() {
        viewport = viewport.with_active(false).with_window_level(egui::WindowLevel::AlwaysOnBottom);
    }
    let options = eframe::NativeOptions { viewport, centered: true, ..Default::default() };
    let result = eframe::run_native("Captura", options, Box::new(move |cc| Ok(Box::new(App::new(&cc.egui_ctx, a)))));
    if let Err(e) = result {
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Captura")
            .set_description(format!("Não consegui abrir a janela: {e}"))
            .show();
        std::process::exit(1);
    }
}

fn head(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("head".into()))
}

fn semi(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("semi".into()))
}

fn body(size: f32) -> FontId {
    FontId::proportional(size)
}

fn dress(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let base = fonts.families[&FontFamily::Proportional].clone();
    let dir = PathBuf::from(std::env::var_os("WINDIR").unwrap_or("C:\\Windows".into())).join("Fonts");
    for (family, file) in [
        (FontFamily::Proportional, "segoeui.ttf"),
        (FontFamily::Name("semi".into()), "seguisb.ttf"),
        (FontFamily::Name("head".into()), "bahnschrift.ttf"),
    ] {
        let mut list = base.clone();
        if let Ok(data) = std::fs::read(dir.join(file)) {
            fonts.font_data.insert(file.into(), Arc::new(FontData::from_owned(data)));
            list.insert(0, file.into());
        }
        fonts.families.insert(family, list);
    }
    ctx.set_fonts(fonts);
    ctx.set_theme(egui::Theme::Light);
    ctx.global_style_mut(|s| {
        use egui::TextStyle::*;
        s.text_styles = [(Small, body(12.5)), (Body, body(14.5)), (Button, semi(14.0)), (Heading, head(18.0)), (Monospace, FontId::monospace(13.0))].into();
        s.spacing.item_spacing = vec2(10.0, 8.0);
        s.spacing.button_padding = vec2(12.0, 6.0);
        s.spacing.interact_size.y = 32.0;
        let v = &mut s.visuals;
        v.panel_fill = PAGE;
        v.window_fill = SHEET;
        v.extreme_bg_color = SHEET;
        v.override_text_color = None;
        v.selection.bg_fill = Color32::from_rgb(0xF0, 0xB9, 0xA9);
        v.selection.stroke = Stroke::new(1.0, INK);
        v.hyperlink_color = HOT_DARK;
        let r = CornerRadius::same(4);
        for (w, fill, line) in [
            (&mut v.widgets.noninteractive, PAGE, LINE),
            (&mut v.widgets.inactive, SHEET, LINE),
            (&mut v.widgets.hovered, Color32::WHITE, SOFT),
            (&mut v.widgets.active, LIST, INK),
            (&mut v.widgets.open, SHEET, SOFT),
        ] {
            w.bg_fill = fill;
            w.weak_bg_fill = fill;
            w.bg_stroke = Stroke::new(1.0, line);
            w.fg_stroke = Stroke::new(1.0, INK);
            w.corner_radius = r;
            w.expansion = 0.0;
        }
    });
}

fn settings_file() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("APPDATA")?).join("Captura").join("settings.json"))
}

struct App {
    work: Work,
    /// The files the person opened.
    presets: Vec<Preset>,
    /// Names of the opened files that only TONEX itself can load (.txm), still to be recorded.
    by_tonex: Vec<String>,
    /// For presets that came from an opened folder: the folder their file goes to, inside the chosen one.
    places: HashMap<PathBuf, PathBuf>,
    chosen: HashSet<PathBuf>,
    search: String,
    folder: PathBuf,
    quality: usize,
    live_name: String,
    has_tonex: bool,
    asking_to_leave: bool,
    leaving: bool,
    picture: Option<PathBuf>,
    frames: u32,
}

impl App {
    fn new(ctx: &egui::Context, args: Args) -> App {
        dress(ctx);
        let saved: serde_json::Value =
            settings_file().and_then(|f| std::fs::read(f).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let plugin = library::plugin();
        let nam = signal::find_official();
        let mut app = App {
            has_tonex: plugin.is_some(),
            work: Work::start(plugin, saved["pace"].as_f64().map_or(PROCESSOR_PACE, |p| p.clamp(0.001, 5.0) as f32), saved["card"].as_str().map(Into::into), nam.as_deref()),
            presets: vec![],
            by_tonex: vec![],
            places: HashMap::new(),
            chosen: HashSet::new(),
            search: String::new(),
            folder: saved["folder"].as_str().map_or_else(|| library::documents().join("NAM"), PathBuf::from),
            quality: saved["quality"].as_u64().map_or(1, |q| q.min(2) as usize),
            live_name: String::new(),
            asking_to_leave: false,
            leaving: false,
            picture: args.picture,
            frames: args.frames,
        };
        app.bring(&args.files);
        if args.start {
            app.convert();
        }
        app
    }

    fn save_settings(&self) {
        let Some(f) = settings_file() else { return };
        let (pace, card) = { let s = self.work.look(); (s.pace, s.card.clone()) };
        let v = serde_json::json!({ "folder": self.folder.to_string_lossy(), "quality": self.quality, "pace": pace, "card": card });
        let _ = std::fs::create_dir_all(f.parent().unwrap());
        let _ = std::fs::write(f, v.to_string());
    }

    fn say(&self, bad: bool, text: impl Into<String>) {
        self.work.look().notice = Some((bad, text.into()));
    }

    /// Files dropped on the window or chosen by hand.
    fn bring(&mut self, files: &[PathBuf]) {
        for f in files {
            if f.is_dir() {
                self.bring_folder(f);
                continue;
            }
            let ext = f.extension().unwrap_or_default().to_string_lossy().to_lowercase();
            match ext.as_str() {
                "txp" if f.is_file() => {
                    let f = std::path::absolute(f).unwrap_or(f.clone());
                    if !self.presets.iter().any(|p| p.path == f) {
                        self.presets.insert(0, library::from_file(&f));
                    }
                    self.chosen.insert(f);
                    self.search.clear();
                }
                "txm" if f.is_file() => {
                    self.bring_txm(f);
                    self.say(false, TXM);
                }
                "txp" | "txm" => self.say(true, format!("Não encontrei o ficheiro {}.", f.display())),
                "wav" => self.recording(f),
                _ => self.say(true, "Só sei abrir ficheiros do TONEX (.txp e .txm)."),
            }
        }
    }

    /// Only TONEX can load these, so they wait in the part of the window that goes through it.
    fn bring_txm(&mut self, f: &Path) {
        let name = f.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        if !self.by_tonex.contains(&name) {
            self.by_tonex.push(name);
        }
        if self.live_name.is_empty() {
            self.live_name = self.by_tonex[0].clone();
        }
    }

    /// A whole folder, such as a downloaded pack, with the folders inside it.
    fn bring_folder(&mut self, folder: &Path) {
        let folder = std::path::absolute(folder).unwrap_or(folder.into());
        let (found, whole) = library::inside(&folder);
        let (found, txm): (Vec<_>, Vec<_>) = found.into_iter().partition(|(p, _)| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("txp")));
        for (f, _) in &txm {
            self.bring_txm(f);
        }
        if found.is_empty() {
            if txm.is_empty() {
                self.say(true, "Não encontrei ficheiros do TONEX (.txp ou .txm) nessa pasta.");
            } else {
                self.say(false, TXM);
            }
            return;
        }
        let known: HashMap<PathBuf, String> = self.presets.iter().map(|p| (p.path.clone(), p.name.clone())).collect();
        let mut new = vec![];
        let mut same: HashMap<PathBuf, usize> = HashMap::new();
        let (mut ready, mut done) = (0, 0);
        for (path, place) in found {
            let name = known.get(&path).cloned().unwrap_or_else(|| {
                let p = library::from_file(&path);
                let name = p.name.clone();
                new.push(p);
                name
            });
            // Opening the same folder again carries on where it stopped.
            let to = self.folder.join(&place);
            let n = same.entry(nth_name(&to, &name.to_lowercase(), 1)).or_default();
            *n += 1;
            if nth_name(&to, &name, *n).exists() {
                done += 1;
                self.chosen.remove(&path);
            } else {
                ready += 1;
                self.chosen.insert(path.clone());
            }
            self.places.insert(path, place);
        }
        self.presets.splice(0..0, new);
        self.search.clear();
        let name = folder.file_name().unwrap_or(folder.as_os_str()).to_string_lossy();
        let mut text = format!("Pasta “{name}”: {}.", count(ready, "ficheiro escolhido", "ficheiros escolhidos"));
        if done > 0 {
            text += &format!(" {} já com ficheiro .nam no destino, por isso {} por escolher.", count(done, "está", "estão"), if done == 1 { "ficou" } else { "ficaram" });
        }
        if !txm.is_empty() {
            text += &format!(" Há também {} .txm, que só {} pelo TONEX: vê ao fundo.", count(txm.len(), "ficheiro", "ficheiros"), if txm.len() == 1 { "passa" } else { "passam" });
        }
        if !whole {
            text +=" A pasta é demasiado grande e só li uma parte. Abre uma mais pequena.";
        }
        self.say(!whole, text);
    }

    /// Uses NAM's own test signal from now on, and keeps a copy for the next time.
    fn adopt(&self, nam: &[f32], from: &Path) {
        self.work.use_official(nam);
        let kept = signal::official_place().is_some_and(|to| {
            let _ = std::fs::create_dir_all(to.parent().unwrap());
            signal::official(&to).is_ok() || std::fs::copy(from, to).is_ok()
        });
        self.say(false, if kept {
            "Sinal de teste oficial do NAM guardado. As próximas conversões já o usam."
        } else {
            "As próximas conversões já usam o sinal de teste oficial do NAM, mas não o consegui guardar para a próxima vez."
        });
    }

    fn recording(&self, f: &Path) {
        if let Ok(nam) = signal::official(f) {
            return self.adopt(&nam, f);
        }
        match self.work.open_recording(f) {
            Ok(source) => {
                let name = f.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                self.work.add(source, name, self.steps(), self.folder.clone());
            }
            Err(e) => self.say(true, e),
        }
    }

    fn steps(&self) -> usize {
        QUALITY[self.quality].1
    }

    fn convert(&mut self) {
        for p in self.presets.iter().filter(|p| self.chosen.contains(&p.path)) {
            let folder = self.places.get(&p.path).map_or_else(|| self.folder.clone(), |at| self.folder.join(at));
            self.work.add(Source::Preset(p.path.clone()), p.name.clone(), self.steps(), folder);
        }
        self.chosen.clear();
    }

    fn list(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Ficheiros a converter").font(head(18.0)).color(INK));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let any = !self.presets.is_empty() || !self.by_tonex.is_empty();
                if any && ui.button("Esvaziar").on_hover_text("Tira os ficheiros que abriste. Não apaga nada do computador.").clicked() {
                    self.presets.clear();
                    if !self.by_tonex.is_empty() {
                        self.by_tonex.clear();
                        self.live_name.clear();
                    }
                    self.places.clear();
                    self.chosen.clear();
                    self.search.clear();
                }
            });
        });
        ui.horizontal(|ui| {
            if ui.button("Abrir ficheiros").clicked()
                && let Some(f) = rfd::FileDialog::new().set_parent(frame).add_filter("Ficheiros do TONEX", &["txp", "txm"]).pick_files()
            {
                self.bring(&f);
            }
            if ui.button("Abrir uma pasta").on_hover_text("Escolhe todos os ficheiros da pasta e das pastas dentro dela. Também a podes largar em cima desta janela.").clicked()
                && let Some(f) = rfd::FileDialog::new().set_parent(frame).pick_folder()
            {
                self.bring(&[f]);
            }
        });
        if self.presets.is_empty() {
            ui.add_space(24.0);
            ui.label(RichText::new("Abre ficheiros .txp ou uma pasta com eles, ou larga-os em cima desta janela.").color(SOFT));
            return;
        }
        ui.add(egui::TextEdit::singleline(&mut self.search).hint_text("Procurar por nome").desired_width(f32::INFINITY).margin(Margin::symmetric(10, 7)));
        let words: Vec<String> = self.search.to_lowercase().split_whitespace().map(Into::into).collect();
        let place = |p: &Preset| self.places.get(&p.path).map(|at| at.display().to_string()).unwrap_or_default();
        let shown: Vec<&Preset> = self
            .presets
            .iter()
            .filter(|p| {
                let all = format!("{} {}", p.name, place(p)).to_lowercase();
                words.iter().all(|w| all.contains(w.as_str()))
            })
            .collect();
        ui.horizontal(|ui| {
            let n = self.chosen.len();
            let text = if n == 0 { count(shown.len(), "ficheiro", "ficheiros") } else { count(n, "escolhido", "escolhidos") };
            ui.label(RichText::new(text).color(SOFT));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.add_enabled(n > 0, egui::Button::new("Limpar").frame(false)).clicked() {
                    self.chosen.clear();
                }
                let missing = shown.iter().any(|p| !self.chosen.contains(&p.path));
                if ui.add_enabled(missing, egui::Button::new("Escolher todos").frame(false)).clicked() {
                    self.chosen.extend(shown.iter().map(|p| p.path.clone()));
                }
            });
        });
        if shown.is_empty() {
            ui.add_space(24.0);
            ui.label(RichText::new("Nenhum ficheiro com essas palavras.").color(SOFT));
            return;
        }
        ui.spacing_mut().item_spacing.y = 0.0;
        egui::ScrollArea::vertical().auto_shrink(false).show_rows(ui, ROW, shown.len(), |ui, range| {
            for p in &shown[range] {
                let on = self.chosen.contains(&p.path);
                if preset_row(ui, &p.name, &place(p), on) {
                    if on {
                        self.chosen.remove(&p.path);
                    } else {
                        self.chosen.insert(p.path.clone());
                    }
                }
            }
        });
    }

    fn settings(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        let (pace, setup, official, card) = { let s = self.work.look(); (s.pace, s.setup, s.signal.official, s.card.clone()) };
        ui.horizontal(|ui| {
            ui.label(RichText::new("Guardar em").color(SOFT));
            let width = (ui.available_width() - 180.0).max(120.0);
            let g = one_line(ui, &self.folder.display().to_string(), semi(14.5), INK, width);
            ui.add(egui::Label::new(g)).on_hover_text(self.folder.display().to_string());
            if ui.button("Mudar").clicked()
                && let Some(f) = rfd::FileDialog::new().set_parent(frame).set_directory(&self.folder).pick_folder()
            {
                self.folder = f;
                self.save_settings();
            }
            if self.folder.is_dir() && ui.button("Abrir").clicked() {
                let _ = std::process::Command::new("explorer").arg(&self.folder).spawn();
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Qualidade").color(SOFT));
            ui.spacing_mut().item_spacing.x = 4.0;
            for (i, (name, steps)) in QUALITY.iter().enumerate() {
                let on = self.quality == i;
                let text = RichText::new(format!("{name}, {}", minutes(*steps as f32 * pace + setup))).color(if on { SHEET } else { INK });
                let b = egui::Button::new(text).fill(if on { INK } else { SHEET });
                if ui.add(b).on_hover_text("Tempo por som, neste computador. Mais tempo aproxima mais o resultado do original.").clicked() {
                    self.quality = i;
                    self.save_settings();
                }
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let n = self.chosen.len();
            let text = if n == 0 { "Converter".into() } else { format!("Converter {}", count(n, "som", "sons")) };
            if hot_button(ui, &text, n > 0 && self.has_tonex) {
                self.convert();
            }
            let hint = if !self.has_tonex {
                "Não encontrei o TONEX instalado neste computador.".into()
            } else if n == 0 {
                if self.presets.is_empty() { "Abre primeiro um ficheiro .txp." } else { "Escolhe um ou mais ficheiros na lista." }.into()
            } else {
                let with = match card.as_deref() {
                    None => "",
                    Some("") => ", só com o processador",
                    Some(_) => ", com a placa gráfica",
                };
                format!("Demora {}{with}.", minutes(n as f32 * (self.steps() as f32 * pace + setup)))
            };
            let hint = ui.label(RichText::new(hint).color(SOFT));
            if let Some(name) = card.filter(|c| !c.is_empty()) {
                hint.on_hover_text(format!("A usar: {name}"));
            }
        });
        if !official {
            ui.add_space(4.0);
            ui.label(RichText::new("Falta o sinal de teste oficial do NAM, o ficheiro input.wav. Sem ele a conversão funciona, mas o resultado fica menos fiel ao original.").color(HOT_DARK));
            ui.horizontal(|ui| {
                if ui.button("Escolher o input.wav").clicked()
                    && let Some(f) = rfd::FileDialog::new().set_parent(frame).add_filter("WAV", &["wav"]).pick_file()
                {
                    match signal::official(&f) {
                        Ok(nam) => self.adopt(&nam, &f),
                        Err(e) => self.say(true, e),
                    }
                }
                ui.hyperlink_to("Onde o descarregar", "https://neural-amp-modeler.readthedocs.io/en/latest/tutorials/gui.html");
            });
        }
    }

    fn live(&mut self, ui: &mut Ui) {
        let live = self.work.look().live.clone();
        if let Some(next) = self.by_tonex.first() {
            let more = match self.by_tonex.len() - 1 {
                0 => String::new(),
                n => format!(" Depois {} mais {n}.", if n == 1 { "falta" } else { "faltam" }),
            };
            ui.label(RichText::new(format!("A seguir: {next}.txm.{more}")).font(semi(14.5)).color(INK));
        }
        match live {
            Live::Closed => {
                ui.label(RichText::new("Só o TONEX sabe ler um .txm. Importa-o no TONEX, abre-o a partir daqui, escolhe esse som e grava. Os efeitos são desligados sozinhos, só fica a captura.").color(SOFT));
                if ui.add_enabled(self.has_tonex, egui::Button::new("Abrir o TONEX")).clicked() {
                    self.work.show_window();
                }
            }
            Live::Opening => {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().color(HOT));
                    ui.label("A abrir o TONEX");
                });
            }
            Live::Recording(p) => {
                ui.label("A gravar o som do TONEX. Não mexas nele durante uns segundos.");
                bar(ui, p);
            }
            Live::Open { window } => {
                ui.label(RichText::new("Escolhe o som na janela do TONEX, dá-lhe um nome e grava. Essa janela não toca som, serve só para escolher.").color(SOFT));
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.live_name).hint_text("Nome do som").desired_width(200.0).margin(Margin::symmetric(10, 7)));
                    if hot_button(ui, "Gravar este som", true) {
                        let name = self.live_name.trim();
                        let name = if name.is_empty() { "Som do TONEX" } else { name }.to_string();
                        self.work.take(name, self.steps(), self.folder.clone());
                        if !self.by_tonex.is_empty() {
                            self.by_tonex.remove(0);
                        }
                        self.live_name = self.by_tonex.first().cloned().unwrap_or_default();
                    }
                    if !window && ui.button("Mostrar o TONEX").clicked() {
                        self.work.show_window();
                    }
                    if ui.button("Fechar o TONEX").clicked() {
                        self.work.close_window();
                    }
                });
            }
        }
    }

    fn by_hand(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        egui::CollapsingHeader::new(RichText::new("Gravar à mão no REAPER").color(SOFT)).show(ui, |ui| {
            ui.label("Se o TONEX não abrir a partir daqui: guarda o sinal de teste, passa-o por uma pista com o TONEX no REAPER, exporta em WAV a 48000 Hz e abre aqui essa gravação.");
            ui.horizontal(|ui| {
                if ui.button("Guardar sinal de teste").clicked()
                    && let Some(f) = rfd::FileDialog::new().set_parent(frame).add_filter("WAV", &["wav"]).set_file_name("sinal de teste.wav").save_file()
                {
                    match self.work.save_signal(&f) {
                        Ok(()) => self.say(false, format!("Sinal de teste guardado em {}.", f.display())),
                        Err(e) => self.say(true, e),
                    }
                }
                if ui.button("Abrir gravação").clicked()
                    && let Some(f) = rfd::FileDialog::new().set_parent(frame).add_filter("WAV", &["wav"]).pick_file()
                {
                    self.recording(&f);
                }
            });
        });
    }

    fn queue(&mut self, ui: &mut Ui) {
        let (mut stop, mut clear, mut stop_all) = (None, false, false);
        {
            let s = self.work.look();
            if s.jobs.is_empty() {
                return;
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let left = s.left();
                titled(ui, "Conversões", head(18.0), INK, &progress(&s.jobs, left), SOFT);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if s.jobs.iter().any(|j| j.state.over()) {
                        clear = ui.add(egui::Button::new("Limpar terminadas").frame(false)).clicked();
                    }
                    if s.jobs.iter().filter(|j| !j.state.over()).count() > 1 {
                        stop_all = ui.add(egui::Button::new("Parar tudo").frame(false)).clicked();
                    }
                });
            });
            // What is running comes first, then what waits, what failed, and the newest results.
            let rank = |j: &Job| match j.state {
                State::Waiting => 1,
                State::Failed(_) => 2,
                ref s if s.over() => 3,
                _ => 0,
            };
            let mut order: Vec<&Job> = s.jobs.iter().collect();
            order.sort_by_key(|j| (rank(j), if rank(j) > 1 { u64::MAX - j.id } else { j.id }));
            // A long queue would push the results out of sight.
            let waiting = order.iter().filter(|j| rank(j) == 1).count();
            let hidden = if waiting > WAITING + 1 { waiting - WAITING } else { 0 };
            let first = order.iter().position(|j| rank(j) == 1).unwrap_or(0) + WAITING;
            for (i, j) in order.into_iter().enumerate() {
                if hidden > 0 && (first..first + hidden).contains(&i) {
                    if i == first {
                        ui.label(RichText::new(format!("e mais {hidden} à espera")).color(SOFT));
                    }
                    continue;
                }
                ui.push_id(j.id, |ui| {
                    Frame::new().fill(SHEET).corner_radius(4).inner_margin(Margin::symmetric(14, 10)).show(ui, |ui| {
                        if job_row(ui, j, s.pace) {
                            stop = Some(j.id);
                        }
                    });
                });
            }
            if s.jobs.iter().any(|j| matches!(j.state, State::Done { .. })) {
                ui.label(
                    RichText::new("Cada ficheiro leva o som completo do preset. Se já se ouve a coluna, não juntes outra (IR) no leitor NAM.").small().color(SOFT),
                );
            }
        }
        if let Some(id) = stop {
            self.work.stop(id);
        }
        if stop_all {
            self.work.stop_all();
        }
        if clear {
            self.work.clear_finished();
        }
    }

    fn notice(&mut self, ui: &mut Ui) {
        let Some((bad, text)) = self.work.look().notice.clone() else { return };
        let mut close = false;
        Frame::new().fill(if bad { HOT_DARK } else { INK }).corner_radius(4).inner_margin(Margin::symmetric(14, 10)).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    close = ui.add(egui::Button::new(RichText::new("Fechar").color(SHEET)).frame(false)).clicked();
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        ui.add(egui::Label::new(RichText::new(text).color(SHEET)).wrap());
                    });
                });
            });
        });
        ui.add_space(6.0);
        if close {
            self.work.look().notice = None;
        }
    }

    fn picture(&mut self, ctx: &egui::Context) {
        ctx.request_repaint();
        if self.frames > 0 {
            self.frames -= 1;
        } else if let Some(file) = self.picture.take() {
            let ctx2 = ctx.clone();
            ctx.request_screenshot(move |img: Arc<egui::ColorImage>| {
                if let Err(e) = save_png(&file, &img) {
                    eprintln!("{}: {e}", file.display());
                }
                ctx2.send_viewport_cmd(egui::ViewportCommand::Close);
                ctx2.request_repaint();
            });
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let picturing = self.picture.is_some();
        if picturing {
            self.picture(&ctx);
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if !dropped.is_empty() {
            self.bring(&dropped);
        }
        let busy = {
            let s = self.work.look();
            if s.live != Live::Closed || s.card.is_none() || s.jobs.iter().any(|j| !j.state.over()) {
                ctx.request_repaint_after(Duration::from_millis(100));
            }
            s.jobs.iter().any(|j| !j.state.over())
        };
        // While a picture is being taken the window closes by itself, without questions.
        if ctx.input(|i| i.viewport().close_requested()) && busy && !self.leaving && ctx.input(|i| i.viewport().focused == Some(true)) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.asking_to_leave = true;
        }

        egui::Panel::top("top").frame(Frame::new().fill(INK).inner_margin(Margin::symmetric(24, 14))).show_separator_line(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                titled(ui, "Captura", head(26.0), SHEET, "Do TONEX para o leitor NAM", LINE);
            });
        });
        egui::Panel::left("list")
            .frame(Frame::new().fill(LIST).inner_margin(Margin { left: 24, right: 16, top: 16, bottom: 0 }))
            .resizable(false)
            .exact_size(400.0)
            .show_separator_line(false)
            .show(ui, |ui| self.list(ui, frame));
        egui::CentralPanel::default().frame(Frame::new().fill(PAGE).inner_margin(Margin { left: 24, right: 12, top: 16, bottom: 0 })).show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                Frame::new().inner_margin(Margin { right: 12, bottom: 20, ..Margin::ZERO }).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.notice(ui);
                    self.settings(ui, frame);
                    self.queue(ui);
                    ui.add_space(14.0);
                    // Out of the way until a file needs it.
                    let needed = !self.by_tonex.is_empty() || self.work.look().live != Live::Closed;
                    egui::CollapsingHeader::new(RichText::new("Ficheiros .txm, ou um .txp que não abra").color(SOFT)).open(needed.then_some(true)).show(ui, |ui| {
                        self.live(ui);
                        ui.add_space(6.0);
                        self.by_hand(ui, frame);
                    });
                });
            });
        });

        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop")));
            let r = ctx.content_rect();
            p.rect_filled(r, 0, INK.gamma_multiply(0.85));
            p.text(r.center(), egui::Align2::CENTER_CENTER, "Larga aqui os ficheiros do TONEX ou a pasta deles", head(26.0), SHEET);
        }
        if self.asking_to_leave {
            egui::Modal::new(egui::Id::unique("leave")).show(&ctx, |ui| {
                ui.set_width(360.0);
                ui.label(RichText::new("Ainda há sons a converter").font(head(20.0)).color(INK));
                ui.label("Se saíres agora, os que não acabaram perdem-se.");
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if hot_button(ui, "Continuar a converter", true) {
                        self.asking_to_leave = false;
                    }
                    if ui.button("Sair mesmo assim").clicked() {
                        self.leaving = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
            });
        }
    }

    fn on_exit(&mut self) {
        self.save_settings();
        self.work.leave();
    }
}

fn save_png(file: &Path, img: &egui::ColorImage) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(d) = file.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(file)?), img.width() as u32, img.height() as u32);
    e.set_color(png::ColorType::Rgba);
    let data: Vec<u8> = img.pixels().iter().flat_map(|p| p.to_array()).collect();
    e.write_header()?.write_image_data(&data)?;
    Ok(())
}

fn count(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// How the whole list is going, in words.
fn progress(jobs: &[Job], left: Duration) -> String {
    let failed = jobs.iter().filter(|j| matches!(j.state, State::Failed(_))).count();
    let done = jobs.iter().filter(|j| matches!(j.state, State::Done { .. })).count();
    let mut v = vec![];
    if jobs.len() > 1 {
        v.push(format!("{done} de {} {}", jobs.len(), if done == 1 { "pronta" } else { "prontas" }));
        if failed > 0 {
            v.push(count(failed, "falhou", "falharam"));
        }
    }
    if !left.is_zero() {
        v.push(missing(left));
    }
    v.join(", ")
}

fn minutes(s: f32) -> String {
    let m = (s / 60.0).round().max(1.0) as u32;
    if m < 60 { format!("cerca de {m} min") } else { format!("cerca de {} h {:02} min", m / 60, m % 60) }
}

fn missing(d: Duration) -> String {
    let s = d.as_secs();
    if s < 60 { "falta menos de 1 min".into() } else { format!("faltam {}", minutes(s as f32)) }
}

fn percent(e: f32) -> String {
    let p = e * 100.0;
    format!("{} %", if p < 10.0 { format!("{p:.1}") } else { format!("{p:.0}") }.replace('.', ","))
}

/// Text cut to one line that fits the width.
fn one_line(ui: &Ui, text: &str, font: FontId, color: Color32, width: f32) -> Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(text.into(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width);
    ui.painter().layout_job(job)
}

/// A title and a smaller note after it, sitting on the same line of writing.
fn titled(ui: &mut Ui, title: &str, font: FontId, color: Color32, note: &str, note_color: Color32) {
    let title = one_line(ui, title, font, color, f32::INFINITY);
    let left = title.size().x + 14.0;
    let note = one_line(ui, note, body(14.5), note_color, (ui.available_width() - left).max(0.0));
    let line = |g: &egui::Galley| g.rows.first().and_then(|r| Some(r.pos.y + r.glyphs.first()?.pos.y));
    let drop = line(&title).zip(line(&note)).map_or(0.0, |(a, b)| a - b);
    let size = vec2(left + note.size().x, title.size().y.max(drop + note.size().y));
    let (rect, r) = ui.allocate_exact_size(size, egui::Sense::hover());
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, format!("{} {}", title.text(), note.text())));
    ui.painter().galley(rect.min, title.clone(), color);
    ui.painter().galley(rect.min + vec2(left, drop), note.clone(), note_color);
}

fn hot_button(ui: &mut Ui, text: &str, on: bool) -> bool {
    ui.scope(|ui| {
        let w = &mut ui.visuals_mut().widgets;
        for (s, fill) in [(&mut w.inactive, HOT), (&mut w.hovered, HOT_DARK), (&mut w.active, INK), (&mut w.noninteractive, LINE)] {
            s.weak_bg_fill = fill;
            s.bg_stroke = Stroke::NONE;
            s.fg_stroke = Stroke::new(1.0, if on { Color32::WHITE } else { SOFT });
        }
        if !on {
            // Plain grey instead of a washed-out red nobody can read.
            ui.visuals_mut().widgets.inactive.weak_bg_fill = LINE;
            ui.visuals_mut().disabled_alpha = 1.0;
        }
        ui.add_enabled(on, egui::Button::new(RichText::new(text).font(semi(15.0))).min_size(vec2(0.0, 36.0))).clicked()
    })
    .inner
}

fn bar(ui: &mut Ui, at: f32) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 4.0), Sense::hover());
    ui.painter().rect_filled(r, 2, LINE);
    ui.painter().rect_filled(Rect::from_min_size(r.min, vec2(r.width() * at.clamp(0.0, 1.0), r.height())), 2, HOT);
}

fn preset_row(ui: &mut Ui, name: &str, place: &str, on: bool) -> bool {
    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), ROW), Sense::click());
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, on, name));
    let r = r.with_max_x(r.max.x - 8.0);
    let paint = ui.painter();
    if on || resp.hovered() {
        paint.rect_filled(r.shrink2(vec2(0.0, 1.0)), 4, if on { SHEET } else { PAGE });
    }
    if resp.has_focus() {
        paint.rect_stroke(r.shrink2(vec2(0.0, 1.0)), 4, Stroke::new(1.5, INK), StrokeKind::Inside);
    }
    let c = Rect::from_center_size(pos2(r.min.x + 18.0, r.center().y), Vec2::splat(16.0));
    if on {
        paint.rect_filled(c, 3, HOT);
        let at = |x, y| c.min + vec2(x, y);
        paint.add(egui::Shape::line(vec![at(3.5, 8.5), at(6.8, 11.6), at(12.5, 4.8)], Stroke::new(2.0, Color32::WHITE)));
    } else {
        paint.rect_stroke(c, 3, Stroke::new(1.0, SOFT), StrokeKind::Inside);
    }
    let x = c.max.x + 12.0;
    let width = r.max.x - 10.0 - x;
    let name = one_line(ui, name, semi(14.5), INK, width);
    if place.is_empty() {
        paint.galley(pos2(x, r.center().y - name.size().y / 2.0), name, INK);
    } else {
        paint.galley(pos2(x, r.min.y + 3.0), name, INK);
        paint.galley(pos2(x, r.min.y + 22.0), one_line(ui, place, body(12.5), SOFT, width), SOFT);
    }
    resp.clicked()
}

fn verdict(e: f32) -> &'static str {
    match e {
        e if e < 0.01 => "Praticamente igual ao original",
        e if e < 0.035 => "Muito parecido com o original",
        e if e < 0.1 => "Parecido, com diferenças que se podem ouvir",
        e if e < 0.3 => "Pouco parecido com o original",
        _ => "Não ficou bom",
    }
}

/// What the file could not keep, in words.
fn warning(l: Lost) -> Option<String> {
    if l.unsure {
        return Some("Não consegui confirmar que os efeitos do TONEX ficaram desligados. Ouve o resultado: se tiver reverb ou outro efeito, abre o TONEX a partir daqui, desliga-o e grava de novo.".into());
    }
    let mut v = vec![];
    if l.echo {
        v.push("reverb ou eco");
    }
    if l.moving {
        v.push("efeitos que mudam com o tempo");
    }
    if l.stereo {
        v.push("som estéreo");
    }
    let last = v.pop()?;
    let list = if v.is_empty() { last.into() } else { format!("{} e {last}", v.join(", ")) };
    Some(format!("Esta gravação tem {list}, que um ficheiro NAM não consegue guardar. O resultado pode soar diferente do original."))
}

/// Draws one conversion; true when the person wants it stopped.
fn job_row(ui: &mut Ui, j: &Job, pace: f32) -> bool {
    let mut stop = false;
    ui.set_width(ui.available_width());
    ui.spacing_mut().item_spacing.y = 4.0;
    ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            match &j.state {
                State::Done { path, .. } => {
                    if ui.button("Mostrar na pasta").clicked() {
                        use std::os::windows::process::CommandExt;
                        let _ = std::process::Command::new("explorer").raw_arg(format!("/select,\"{}\"", path.display())).spawn();
                    }
                }
                s if !s.over() => stop = ui.button(if *s == State::Waiting { "Tirar" } else { "Parar" }).clicked(),
                _ => {}
            }
            if j.curve.len() > 1 {
                curve(ui, j);
            }
            ui.with_layout(Layout::top_down(Align::Min), |ui| {
                let name = one_line(ui, &j.name, semi(15.5), INK, ui.available_width());
                ui.label(name);
                let (text, color) = match &j.state {
                    State::Waiting => ("À espera".into(), SOFT),
                    State::Opening => ("A abrir o TONEX".into(), SOFT),
                    State::Recording(_) => ("A gravar o som do TONEX".into(), SOFT),
                    State::Recorded => ("Gravado, à espera da vez".into(), SOFT),
                    State::Learning => (format!("A aprender o som, {}", missing(j.left(pace))), SOFT),
                    State::Done { error, .. } => (format!("{}. Diferença medida: {}", verdict(*error), percent(*error)), INK),
                    State::Failed(e) => (e.clone(), HOT_DARK),
                    State::Stopped => ("Parado, não ficou nenhum ficheiro.".into(), SOFT),
                };
                ui.label(RichText::new(text).color(color));
            });
        });
    });
    match j.state {
        State::Recording(p) => bar(ui, p),
        State::Learning => bar(ui, j.at),
        _ => {}
    }
    if matches!(j.state, State::Learning | State::Done { .. })
        && let Some(w) = warning(j.lost)
    {
        ui.label(RichText::new(w).small().color(HOT_DARK));
    }
    stop
}

/// The difference to the original getting smaller while the sound is learned.
fn curve(ui: &mut Ui, j: &Job) {
    let (r, resp) = ui.allocate_exact_size(vec2(110.0, 34.0), Sense::hover());
    resp.on_hover_text("A diferença para o original, a descer à medida que o som é aprendido");
    let spot = |(at, e): (f32, f32)| {
        // From 100 % at the top to 0.1 % at the bottom.
        let down = (-e.clamp(0.001, 1.0).log10() / 3.0).clamp(0.0, 1.0);
        pos2(r.min.x + r.width() * at, r.min.y + 2.0 + (r.height() - 4.0) * down)
    };
    let mut line: Vec<_> = j.curve.iter().map(|&c| spot(c)).collect();
    let end = pos2(r.min.x + r.width() * j.at, line.last().unwrap().y);
    line.push(end);
    let p = ui.painter();
    p.hline(r.x_range(), r.max.y, Stroke::new(1.0, LINE));
    p.add(egui::Shape::line(line, Stroke::new(1.8, INK)));
    p.circle_filled(end, 3.0, HOT);
}
