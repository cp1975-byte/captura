//! A small VST3 host: loads one effect plugin, shows its window, and runs audio through it.
//! It always runs in a child process, so a crash in the plugin never takes the app down.
#![allow(non_snake_case, non_upper_case_globals)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

use vst3::Steinberg::Vst::*;
use vst3::Steinberg::*;
use vst3::{Class, ComPtr, ComWrapper, Interface};

type Res<T> = Result<T, String>;

pub fn from_w(s: &[TChar]) -> String {
    let n = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    String::from_utf16_lossy(&s[..n].iter().map(|&c| c as u16).collect::<Vec<_>>())
}

fn same_id(a: *const TUID, b: &[u8; 16]) -> bool {
    unsafe { std::slice::from_raw_parts(a as *const u8, 16) == b }
}

// ---------- objects the plugin expects from its host ----------

pub struct MemStream {
    data: RefCell<Vec<u8>>,
    pos: Cell<usize>,
}
impl MemStream {
    pub fn new(data: Vec<u8>) -> ComWrapper<MemStream> {
        ComWrapper::new(MemStream { data: RefCell::new(data), pos: Cell::new(0) })
    }
}
impl Class for MemStream {
    type Interfaces = (IBStream,);
}
impl IBStreamTrait for MemStream {
    unsafe fn read(&self, buffer: *mut c_void, n: int32, got: *mut int32) -> tresult {
        let d = self.data.borrow();
        let p = self.pos.get().min(d.len());
        let k = (n.max(0) as usize).min(d.len() - p);
        unsafe {
            ptr::copy_nonoverlapping(d.as_ptr().add(p), buffer as *mut u8, k);
            if !got.is_null() {
                *got = k as i32;
            }
        }
        self.pos.set(p + k);
        kResultOk
    }
    unsafe fn write(&self, buffer: *mut c_void, n: int32, done: *mut int32) -> tresult {
        let mut d = self.data.borrow_mut();
        let p = self.pos.get();
        let k = n.max(0) as usize;
        if d.len() < p + k {
            d.resize(p + k, 0);
        }
        unsafe {
            ptr::copy_nonoverlapping(buffer as *const u8, d.as_mut_ptr().add(p), k);
            if !done.is_null() {
                *done = k as i32;
            }
        }
        self.pos.set(p + k);
        kResultOk
    }
    unsafe fn seek(&self, pos: int64, mode: int32, result: *mut int64) -> tresult {
        let base = match mode {
            0 => 0,
            1 => self.pos.get() as i64,
            _ => self.data.borrow().len() as i64,
        };
        let p = (base + pos).max(0);
        self.pos.set(p as usize);
        if !result.is_null() {
            unsafe { *result = p };
        }
        kResultOk
    }
    unsafe fn tell(&self, pos: *mut int64) -> tresult {
        unsafe { *pos = self.pos.get() as i64 };
        kResultOk
    }
}

enum Attr {
    Int(i64),
    Float(f64),
    Str(Vec<TChar>),
    Bin(Vec<u8>),
}
struct Attributes(RefCell<HashMap<Vec<u8>, Attr>>);
impl Class for Attributes {
    type Interfaces = (IAttributeList,);
}
fn key(id: IAttrID) -> Vec<u8> {
    unsafe { CStr::from_ptr(id) }.to_bytes().to_vec()
}
impl IAttributeListTrait for Attributes {
    unsafe fn setInt(&self, id: IAttrID, v: int64) -> tresult {
        self.0.borrow_mut().insert(key(id), Attr::Int(v));
        kResultOk
    }
    unsafe fn getInt(&self, id: IAttrID, v: *mut int64) -> tresult {
        match self.0.borrow().get(&key(id)) {
            Some(Attr::Int(x)) => {
                unsafe { *v = *x };
                kResultOk
            }
            _ => kResultFalse,
        }
    }
    unsafe fn setFloat(&self, id: IAttrID, v: f64) -> tresult {
        self.0.borrow_mut().insert(key(id), Attr::Float(v));
        kResultOk
    }
    unsafe fn getFloat(&self, id: IAttrID, v: *mut f64) -> tresult {
        match self.0.borrow().get(&key(id)) {
            Some(Attr::Float(x)) => {
                unsafe { *v = *x };
                kResultOk
            }
            _ => kResultFalse,
        }
    }
    unsafe fn setString(&self, id: IAttrID, s: *const TChar) -> tresult {
        let mut out = vec![];
        let mut i = 0;
        loop {
            let c = unsafe { *s.add(i) };
            out.push(c);
            if c == 0 {
                break;
            }
            i += 1;
        }
        self.0.borrow_mut().insert(key(id), Attr::Str(out));
        kResultOk
    }
    unsafe fn getString(&self, id: IAttrID, s: *mut TChar, bytes: uint32) -> tresult {
        match self.0.borrow().get(&key(id)) {
            Some(Attr::Str(x)) => {
                let n = x.len().min(bytes as usize / 2);
                unsafe { ptr::copy_nonoverlapping(x.as_ptr(), s, n) };
                kResultOk
            }
            _ => kResultFalse,
        }
    }
    unsafe fn setBinary(&self, id: IAttrID, d: *const c_void, n: uint32) -> tresult {
        let v = unsafe { std::slice::from_raw_parts(d as *const u8, n as usize) }.to_vec();
        self.0.borrow_mut().insert(key(id), Attr::Bin(v));
        kResultOk
    }
    unsafe fn getBinary(&self, id: IAttrID, d: *mut *const c_void, n: *mut uint32) -> tresult {
        match self.0.borrow().get(&key(id)) {
            Some(Attr::Bin(x)) => {
                unsafe {
                    *d = x.as_ptr() as *const c_void;
                    *n = x.len() as u32;
                }
                kResultOk
            }
            _ => kResultFalse,
        }
    }
}

struct Message {
    id: RefCell<CString>,
    attrs: ComPtr<IAttributeList>,
}
impl Class for Message {
    type Interfaces = (IMessage,);
}
impl IMessageTrait for Message {
    unsafe fn getMessageID(&self) -> FIDString {
        self.id.borrow().as_ptr()
    }
    unsafe fn setMessageID(&self, id: FIDString) {
        if !id.is_null() {
            *self.id.borrow_mut() = unsafe { CStr::from_ptr(id) }.to_owned();
        }
    }
    unsafe fn getAttributes(&self) -> *mut IAttributeList {
        self.attrs.as_ptr()
    }
}

struct HostApp;
impl Class for HostApp {
    type Interfaces = (IHostApplication,);
}
impl IHostApplicationTrait for HostApp {
    unsafe fn getName(&self, name: *mut String128) -> tresult {
        let out = unsafe { &mut *name };
        out.fill(0);
        for (d, s) in out.iter_mut().zip("Captura".encode_utf16()) {
            *d = s as TChar;
        }
        kResultOk
    }
    unsafe fn createInstance(&self, cid: *mut TUID, _iid: *mut TUID, obj: *mut *mut c_void) -> tresult {
        let attrs = || {
            ComWrapper::new(Attributes(RefCell::new(HashMap::new()))).to_com_ptr::<IAttributeList>().unwrap()
        };
        unsafe {
            if same_id(cid, &IMessage::IID) {
                let m = ComWrapper::new(Message { id: RefCell::new(CString::default()), attrs: attrs() });
                *obj = m.to_com_ptr::<IMessage>().unwrap().into_raw() as *mut c_void;
                kResultOk
            } else if same_id(cid, &IAttributeList::IID) {
                *obj = attrs().into_raw() as *mut c_void;
                kResultOk
            } else {
                *obj = ptr::null_mut();
                kResultFalse
            }
        }
    }
}

#[derive(Default)]
struct Handler {
    edits: RefCell<Vec<(ParamID, f64)>>,
}
impl Class for Handler {
    type Interfaces = (IComponentHandler,);
}
impl IComponentHandlerTrait for Handler {
    unsafe fn beginEdit(&self, _: ParamID) -> tresult {
        kResultOk
    }
    unsafe fn performEdit(&self, id: ParamID, v: ParamValue) -> tresult {
        self.edits.borrow_mut().push((id, v));
        kResultOk
    }
    unsafe fn endEdit(&self, _: ParamID) -> tresult {
        kResultOk
    }
    unsafe fn restartComponent(&self, _flags: int32) -> tresult {
        kResultOk
    }
}

struct Queue {
    id: ParamID,
    v: Cell<f64>,
}
impl Class for Queue {
    type Interfaces = (IParamValueQueue,);
}
impl IParamValueQueueTrait for Queue {
    unsafe fn getParameterId(&self) -> ParamID {
        self.id
    }
    unsafe fn getPointCount(&self) -> int32 {
        1
    }
    unsafe fn getPoint(&self, i: int32, off: *mut int32, v: *mut ParamValue) -> tresult {
        if i != 0 {
            return kResultFalse;
        }
        unsafe {
            *off = 0;
            *v = self.v.get();
        }
        kResultOk
    }
    unsafe fn addPoint(&self, _off: int32, v: ParamValue, index: *mut int32) -> tresult {
        self.v.set(v);
        if !index.is_null() {
            unsafe { *index = 0 };
        }
        kResultOk
    }
}
#[derive(Default)]
struct Changes(RefCell<Vec<ComPtr<IParamValueQueue>>>);
impl Changes {
    fn push(&self, id: ParamID, v: f64) {
        self.0.borrow_mut().push(ComWrapper::new(Queue { id, v: Cell::new(v) }).to_com_ptr().unwrap());
    }
}
impl Class for Changes {
    type Interfaces = (IParameterChanges,);
}
impl IParameterChangesTrait for Changes {
    unsafe fn getParameterCount(&self) -> int32 {
        self.0.borrow().len() as i32
    }
    unsafe fn getParameterData(&self, i: int32) -> *mut IParamValueQueue {
        self.0.borrow().get(i as usize).map_or(ptr::null_mut(), |q| q.as_ptr())
    }
    unsafe fn addParameterData(&self, id: *const ParamID, index: *mut int32) -> *mut IParamValueQueue {
        self.push(unsafe { *id }, 0.0);
        let v = self.0.borrow();
        if !index.is_null() {
            unsafe { *index = v.len() as i32 - 1 };
        }
        v.last().unwrap().as_ptr()
    }
}

struct NoEvents;
impl Class for NoEvents {
    type Interfaces = (IEventList,);
}
impl IEventListTrait for NoEvents {
    unsafe fn getEventCount(&self) -> int32 {
        0
    }
    unsafe fn getEvent(&self, _: int32, _: *mut Event) -> tresult {
        kResultFalse
    }
    unsafe fn addEvent(&self, _: *mut Event) -> tresult {
        kResultOk
    }
}

struct Frame {
    hwnd: isize,
}
impl Class for Frame {
    type Interfaces = (IPlugFrame,);
}
impl IPlugFrameTrait for Frame {
    unsafe fn resizeView(&self, view: *mut IPlugView, size: *mut ViewRect) -> tresult {
        unsafe {
            let r = &mut *size;
            crate::host::size_client(self.hwnd, r.right - r.left, r.bottom - r.top);
            if let Some(v) = vst3::ComRef::from_raw(view) {
                v.onSize(size);
            }
        }
        kResultOk
    }
}

// ---------- the plugin ----------

pub struct Param {
    pub id: u32,
    pub name: String,
    pub steps: i32,
    pub flags: i32,
}

pub struct Plugin {
    component: ComPtr<IComponent>,
    processor: ComPtr<IAudioProcessor>,
    controller: ComPtr<IEditController>,
    handler: ComWrapper<Handler>,
    _host: ComWrapper<HostApp>,
    no_events: ComPtr<IEventList>,
    view: RefCell<Option<ComPtr<IPlugView>>>,
    in_ch: Vec<i32>,
    out_ch: Vec<i32>,
    clock: Cell<i64>,
    rate: f64,
    pub name: String,
}

pub const BLOCK: usize = 512;

/// A `.vst3` is either one file or a folder with the real module inside.
pub fn module_path(p: &Path) -> PathBuf {
    if p.is_dir() {
        let dir = p.join("Contents").join("x86_64-win");
        let named = dir.join(p.file_name().unwrap_or_default());
        if named.exists() {
            return named;
        }
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                if e.path().extension().is_some_and(|x| x.eq_ignore_ascii_case("vst3")) {
                    return e.path();
                }
            }
        }
    }
    p.to_path_buf()
}

impl Plugin {
    pub fn load(path: &Path, rate: f64) -> Res<Plugin> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::*;
        let module = module_path(path);
        let wide: Vec<u16> = module.as_os_str().encode_wide().chain([0]).collect();
        unsafe {
            let lib = LoadLibraryExW(wide.as_ptr(), ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH);
            if lib.is_null() {
                return Err(format!("load:{}", std::io::Error::last_os_error()));
            }
            if let Some(f) = GetProcAddress(lib, c"InitDll".as_ptr() as *const u8) {
                let f: extern "system" fn() -> bool = std::mem::transmute(f);
                if !f() {
                    return Err("load:InitDll".into());
                }
            }
            let f = GetProcAddress(lib, c"GetPluginFactory".as_ptr() as *const u8).ok_or("load:no factory")?;
            let f: extern "system" fn() -> *mut IPluginFactory = std::mem::transmute(f);
            let factory = ComPtr::from_raw(f()).ok_or("load:null factory")?;

            let host = ComWrapper::new(HostApp);
            let host_ptr = host.to_com_ptr::<IHostApplication>().unwrap();
            let ctx = host_ptr.as_ptr() as *mut FUnknown;

            let mut found = None;
            for i in 0..factory.countClasses() {
                let mut info: PClassInfo = std::mem::zeroed();
                if factory.getClassInfo(i, &mut info) != kResultOk {
                    continue;
                }
                let cat = CStr::from_ptr(info.category.as_ptr()).to_string_lossy();
                if cat == "Audio Module Class" {
                    found = Some((info.cid, CStr::from_ptr(info.name.as_ptr()).to_string_lossy().into_owned()));
                    break;
                }
            }
            let (cid, name) = found.ok_or("load:no audio class")?;
            let make = |cid: &TUID, iid: &[u8; 16]| -> Option<*mut c_void> {
                let mut o = ptr::null_mut();
                let r = factory.createInstance(cid.as_ptr() as FIDString, iid.as_ptr() as FIDString, &mut o);
                (r == kResultOk && !o.is_null()).then_some(o)
            };
            let component: ComPtr<IComponent> =
                ComPtr::from_raw(make(&cid, &IComponent::IID).ok_or("load:component")? as *mut IComponent).unwrap();
            if component.initialize(ctx) != kResultOk {
                return Err("load:initialize".into());
            }
            let mut separate = false;
            let controller: ComPtr<IEditController> = match component.cast::<IEditController>() {
                Some(c) => c,
                None => {
                    let mut ccid: TUID = std::mem::zeroed();
                    component.getControllerClassId(&mut ccid);
                    let c = ComPtr::from_raw(
                        make(&ccid, &IEditController::IID).ok_or("load:controller")? as *mut IEditController,
                    )
                    .unwrap();
                    c.initialize(ctx);
                    separate = true;
                    c
                }
            };
            let handler = ComWrapper::new(Handler::default());
            controller.setComponentHandler(handler.to_com_ptr::<IComponentHandler>().unwrap().into_raw());
            if separate {
                if let (Some(a), Some(b)) =
                    (component.cast::<IConnectionPoint>(), controller.cast::<IConnectionPoint>())
                {
                    a.connect(b.as_ptr());
                    b.connect(a.as_ptr());
                }
            }
            let s = MemStream::new(vec![]);
            let sp = s.to_com_ptr::<IBStream>().unwrap();
            if component.getState(sp.as_ptr()) == kResultOk {
                s.pos.set(0);
                controller.setComponentState(sp.as_ptr());
            }

            let processor = component.cast::<IAudioProcessor>().ok_or("load:processor")?;
            let audio = MediaTypes_::kAudio as MediaType;
            let (din, dout) = (BusDirections_::kInput as BusDirection, BusDirections_::kOutput as BusDirection);
            let mut chans = [vec![], vec![]];
            for (k, d) in [din, dout].into_iter().enumerate() {
                for b in 0..component.getBusCount(audio, d) {
                    let mut info: BusInfo = std::mem::zeroed();
                    component.getBusInfo(audio, d, b, &mut info);
                    chans[k].push(info.channelCount);
                }
            }
            let [in_ch, out_ch] = chans;
            if in_ch.is_empty() || out_ch.is_empty() {
                return Err("load:not an effect".into());
            }
            component.activateBus(audio, din, 0, 1);
            component.activateBus(audio, dout, 0, 1);
            let mut setup = ProcessSetup {
                processMode: ProcessModes_::kRealtime as i32,
                symbolicSampleSize: SymbolicSampleSizes_::kSample32 as i32,
                maxSamplesPerBlock: BLOCK as i32,
                sampleRate: rate,
            };
            processor.setupProcessing(&mut setup);
            component.setActive(1);
            processor.setProcessing(1);
            Ok(Plugin {
                component,
                processor,
                controller,
                handler,
                _host: host,
                no_events: ComWrapper::new(NoEvents).to_com_ptr().unwrap(),
                view: RefCell::new(None),
                in_ch,
                out_ch,
                clock: Cell::new(0),
                rate,
                name,
            })
        }
    }

    pub fn latency(&self) -> usize {
        unsafe { self.processor.getLatencySamples() as usize }
    }

    pub fn params(&self) -> Vec<Param> {
        unsafe {
            (0..self.controller.getParameterCount())
                .filter_map(|i| {
                    let mut p: ParameterInfo = std::mem::zeroed();
                    (self.controller.getParameterInfo(i, &mut p) == kResultOk).then(|| Param {
                        id: p.id,
                        name: from_w(&p.title),
                        steps: p.stepCount,
                        flags: p.flags as i32,
                    })
                })
                .collect()
        }
    }
    pub fn get(&self, id: u32) -> f64 {
        unsafe { self.controller.getParamNormalized(id) }
    }
    pub fn text(&self, id: u32, v: f64) -> String {
        unsafe {
            let mut s: String128 = std::mem::zeroed();
            self.controller.getParamStringByValue(id, v, &mut s);
            from_w(&s)
        }
    }
    pub fn set(&self, id: u32, v: f64) {
        unsafe { self.controller.setParamNormalized(id, v) };
        self.handler.edits.borrow_mut().push((id, v));
    }

    pub fn state(&self) -> (Vec<u8>, Vec<u8>) {
        unsafe {
            let a = MemStream::new(vec![]);
            self.component.getState(a.to_com_ptr::<IBStream>().unwrap().as_ptr());
            let b = MemStream::new(vec![]);
            self.controller.getState(b.to_com_ptr::<IBStream>().unwrap().as_ptr());
            (a.data.take(), b.data.take())
        }
    }
    pub fn set_state(&self, comp: Vec<u8>, ctrl: Vec<u8>) -> bool {
        unsafe {
            let ok = self
                .component
                .setState(MemStream::new(comp.clone()).to_com_ptr::<IBStream>().unwrap().as_ptr())
                == kResultOk;
            self.controller.setComponentState(MemStream::new(comp).to_com_ptr::<IBStream>().unwrap().as_ptr());
            if !ctrl.is_empty() {
                self.controller.setState(MemStream::new(ctrl).to_com_ptr::<IBStream>().unwrap().as_ptr());
            }
            ok
        }
    }

    /// Runs one block (up to BLOCK samples). The same mono input goes to every input channel.
    pub fn process(&self, input: &[f32], left: &mut [f32], right: &mut [f32]) {
        let n = input.len();
        assert!(n <= BLOCK && left.len() == n && right.len() == n);
        let changes = ComWrapper::new(Changes::default());
        for (id, v) in self.handler.edits.borrow_mut().drain(..) {
            changes.push(id, v);
        }
        let changes_out = ComWrapper::new(Changes::default());
        let cin = changes.to_com_ptr::<IParameterChanges>().unwrap();
        let cout = changes_out.to_com_ptr::<IParameterChanges>().unwrap();
        unsafe {
            let mut ins: Vec<Vec<Vec<f32>>> = self
                .in_ch
                .iter()
                .enumerate()
                .map(|(b, &c)| (0..c).map(|_| if b == 0 { input.to_vec() } else { vec![0.0; n] }).collect())
                .collect();
            let mut outs: Vec<Vec<Vec<f32>>> =
                self.out_ch.iter().map(|&c| (0..c).map(|_| vec![0.0; n]).collect()).collect();
            let mut ip: Vec<Vec<*mut f32>> =
                ins.iter_mut().map(|b| b.iter_mut().map(|c| c.as_mut_ptr()).collect()).collect();
            let mut op: Vec<Vec<*mut f32>> =
                outs.iter_mut().map(|b| b.iter_mut().map(|c| c.as_mut_ptr()).collect()).collect();
            let bus = |v: &mut Vec<Vec<*mut f32>>| -> Vec<AudioBusBuffers> {
                v.iter_mut()
                    .map(|c| {
                        let mut b: AudioBusBuffers = std::mem::zeroed();
                        b.numChannels = c.len() as i32;
                        b.__field0.channelBuffers32 = c.as_mut_ptr();
                        b
                    })
                    .collect()
            };
            let mut ib = bus(&mut ip);
            let mut ob = bus(&mut op);
            let mut ctx: ProcessContext = std::mem::zeroed();
            ctx.sampleRate = self.rate;
            ctx.projectTimeSamples = self.clock.get();
            ctx.tempo = 120.0;
            ctx.timeSigNumerator = 4;
            ctx.timeSigDenominator = 4;
            ctx.state = (ProcessContext_::StatesAndFlags_::kPlaying
                | ProcessContext_::StatesAndFlags_::kTempoValid
                | ProcessContext_::StatesAndFlags_::kTimeSigValid) as u32;
            let mut data = ProcessData {
                processMode: ProcessModes_::kRealtime as i32,
                symbolicSampleSize: SymbolicSampleSizes_::kSample32 as i32,
                numSamples: n as i32,
                numInputs: ib.len() as i32,
                numOutputs: ob.len() as i32,
                inputs: ib.as_mut_ptr(),
                outputs: ob.as_mut_ptr(),
                inputParameterChanges: cin.as_ptr(),
                outputParameterChanges: cout.as_ptr(),
                inputEvents: self.no_events.as_ptr(),
                outputEvents: self.no_events.as_ptr(),
                processContext: &mut ctx,
            };
            self.processor.process(&mut data);
            // The plugin may change its own parameters (loading a preset does): keep the panel in step.
            for q in changes_out.0.borrow().iter() {
                let (mut o, mut v) = (0, 0.0);
                if q.getPoint(0, &mut o, &mut v) == kResultOk {
                    self.controller.setParamNormalized(q.getParameterId(), v);
                }
            }
            left.copy_from_slice(&outs[0][0]);
            right.copy_from_slice(outs[0].get(1).unwrap_or(&outs[0][0]));
        }
        self.clock.set(self.clock.get() + n as i64);
    }

    pub fn open_view(&self, hwnd: isize) -> Res<(i32, i32)> {
        unsafe {
            let v = ComPtr::from_raw(self.controller.createView(c"editor".as_ptr())).ok_or("view:none")?;
            let frame = ComWrapper::new(Frame { hwnd }).to_com_ptr::<IPlugFrame>().unwrap();
            v.setFrame(frame.into_raw());
            let mut r: ViewRect = std::mem::zeroed();
            v.getSize(&mut r);
            crate::host::size_client(hwnd, r.right - r.left, r.bottom - r.top);
            if v.attached(hwnd as *mut c_void, c"HWND".as_ptr()) != kResultOk {
                return Err("view:attach".into());
            }
            v.getSize(&mut r);
            *self.view.borrow_mut() = Some(v);
            Ok((r.right - r.left, r.bottom - r.top))
        }
    }
    pub fn close_view(&self) {
        if let Some(v) = self.view.borrow_mut().take() {
            unsafe {
                v.removed();
                v.setFrame(ptr::null_mut());
            }
        }
    }
    pub fn view_resized(&self, w: i32, h: i32) {
        if let Ok(b) = self.view.try_borrow() {
            if let Some(v) = b.as_ref() {
                unsafe {
                    if v.canResize() == kResultOk {
                        let mut r = ViewRect { left: 0, top: 0, right: w, bottom: h };
                        v.onSize(&mut r);
                    }
                }
            }
        }
    }
}
