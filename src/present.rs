//! Direct swapchain presentation (engine completion).
//!
//! sevyn-gamed as a Wayland client: creates an xdg_toplevel
//! (app_id "sevyn-game"), hands the wl_display/wl_surface to
//! wgpu as raw handles, and presents rendered frames directly
//! to Genesis — no SHM readback. Genesis adopts the surface
//! into the app window's game-view rect (bridge op adopt with
//! kind "game", same mechanism as Browser/Chromium adoption),
//! so the game pixels composite exactly where the RN
//! SevynGameView sits, clipped to the rect, following move /
//! resize in the same frame. Frame callbacks pace presentation
//! to the compositor (vsync); xdg configure drives swapchain
//! resize.
//!
//! Implementation: libwayland-client via dlopen (no link-time
//! dependency; the image stages the library for the RN host).
//! Interface descriptors for xdg-shell are constructed here
//! (wayland-protocols XML is not a linkable library). Any
//! failure — no WAYLAND_DISPLAY, missing library, no
//! xdg_wm_base — returns Err and the daemon stays on the SHM
//! path, labeled. Nothing here fakes presentation.

#![cfg(feature = "wgpu")]

use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;

// --- libwayland-client FFI shapes (stable C ABI) ---

#[repr(C)]
struct WlMessage {
    name: *const c_char,
    signature: *const c_char,
    types: *const *const WlInterface,
}

#[repr(C)]
struct WlInterface {
    name: *const c_char,
    version: c_int,
    method_count: c_int,
    methods: *const WlMessage,
    event_count: c_int,
    events: *const WlMessage,
}

// Safety: interface descriptors are immutable statics.
unsafe impl Sync for WlMessage {}
unsafe impl Sync for WlInterface {}

macro_rules! cstr {
    ($s:literal) => {
        concat!($s, "\0").as_ptr() as *const c_char
    };
}

// Minimal interface descriptors: only the requests/events we
// marshal. Signatures follow the protocol XML.
struct NullTypes([*const WlInterface; 8]);
unsafe impl Sync for NullTypes {}
static NULL_TYPES: NullTypes = NullTypes([std::ptr::null(); 8]);

static WL_REGISTRY_METHODS: [WlMessage; 1] = [WlMessage {
    name: cstr!("bind"),
    signature: cstr!("usun"),
    types: NULL_TYPES.0.as_ptr(),
}];
static WL_REGISTRY_EVENTS: [WlMessage; 2] = [
    WlMessage {
        name: cstr!("global"),
        signature: cstr!("usu"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("global_remove"),
        signature: cstr!("u"),
        types: NULL_TYPES.0.as_ptr(),
    },
];
static WL_REGISTRY_INTERFACE: WlInterface = WlInterface {
    name: cstr!("wl_registry"),
    version: 1,
    method_count: 1,
    methods: WL_REGISTRY_METHODS.as_ptr(),
    event_count: 2,
    events: WL_REGISTRY_EVENTS.as_ptr(),
};

static WL_COMPOSITOR_METHODS: [WlMessage; 2] = [
    WlMessage {
        name: cstr!("create_surface"),
        signature: cstr!("n"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("create_region"),
        signature: cstr!("n"),
        types: NULL_TYPES.0.as_ptr(),
    },
];
static WL_COMPOSITOR_INTERFACE: WlInterface = WlInterface {
    name: cstr!("wl_compositor"),
    version: 6,
    method_count: 2,
    methods: WL_COMPOSITOR_METHODS.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
};

static WL_SURFACE_METHODS: [WlMessage; 11] = [
    WlMessage {
        name: cstr!("destroy"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("attach"),
        signature: cstr!("?oii"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("damage"),
        signature: cstr!("iiii"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("frame"),
        signature: cstr!("n"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_opaque_region"),
        signature: cstr!("?o"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_input_region"),
        signature: cstr!("?o"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("commit"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_buffer_transform"),
        signature: cstr!("i"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_buffer_scale"),
        signature: cstr!("i"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("damage_buffer"),
        signature: cstr!("iiii"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("offset"),
        signature: cstr!("ii"),
        types: NULL_TYPES.0.as_ptr(),
    },
];
static WL_SURFACE_EVENTS: [WlMessage; 4] = [
    WlMessage {
        name: cstr!("enter"),
        signature: cstr!("o"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("leave"),
        signature: cstr!("o"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("preferred_buffer_scale"),
        signature: cstr!("i"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("preferred_buffer_transform"),
        signature: cstr!("u"),
        types: NULL_TYPES.0.as_ptr(),
    },
];
static WL_SURFACE_INTERFACE: WlInterface = WlInterface {
    name: cstr!("wl_surface"),
    version: 6,
    method_count: 11,
    methods: WL_SURFACE_METHODS.as_ptr(),
    event_count: 4,
    events: WL_SURFACE_EVENTS.as_ptr(),
};

static WL_CALLBACK_EVENTS: [WlMessage; 1] = [WlMessage {
    name: cstr!("done"),
    signature: cstr!("u"),
    types: NULL_TYPES.0.as_ptr(),
}];
static WL_CALLBACK_INTERFACE: WlInterface = WlInterface {
    name: cstr!("wl_callback"),
    version: 1,
    method_count: 0,
    methods: std::ptr::null(),
    event_count: 1,
    events: WL_CALLBACK_EVENTS.as_ptr(),
};

static XDG_WM_BASE_METHODS: [WlMessage; 4] = [
    WlMessage {
        name: cstr!("destroy"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("create_positioner"),
        signature: cstr!("n"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("get_xdg_surface"),
        signature: cstr!("no"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("pong"),
        signature: cstr!("u"),
        types: NULL_TYPES.0.as_ptr(),
    },
];
static XDG_WM_BASE_EVENTS: [WlMessage; 1] = [WlMessage {
    name: cstr!("ping"),
    signature: cstr!("u"),
    types: NULL_TYPES.0.as_ptr(),
}];
static XDG_WM_BASE_INTERFACE: WlInterface = WlInterface {
    name: cstr!("xdg_wm_base"),
    version: 6,
    method_count: 4,
    methods: XDG_WM_BASE_METHODS.as_ptr(),
    event_count: 1,
    events: XDG_WM_BASE_EVENTS.as_ptr(),
};

static XDG_SURFACE_METHODS: [WlMessage; 5] = [
    WlMessage {
        name: cstr!("destroy"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("get_toplevel"),
        signature: cstr!("n"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("get_popup"),
        signature: cstr!("n?oo"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_window_geometry"),
        signature: cstr!("iiii"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("ack_configure"),
        signature: cstr!("u"),
        types: NULL_TYPES.0.as_ptr(),
    },
];
static XDG_SURFACE_EVENTS: [WlMessage; 1] = [WlMessage {
    name: cstr!("configure"),
    signature: cstr!("u"),
    types: NULL_TYPES.0.as_ptr(),
}];
static XDG_SURFACE_INTERFACE: WlInterface = WlInterface {
    name: cstr!("xdg_surface"),
    version: 6,
    method_count: 5,
    methods: XDG_SURFACE_METHODS.as_ptr(),
    event_count: 1,
    events: XDG_SURFACE_EVENTS.as_ptr(),
};

static XDG_TOPLEVEL_METHODS: [WlMessage; 14] = [
    WlMessage {
        name: cstr!("destroy"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_parent"),
        signature: cstr!("?o"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_title"),
        signature: cstr!("s"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_app_id"),
        signature: cstr!("s"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("show_window_menu"),
        signature: cstr!("ouii"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("move"),
        signature: cstr!("ou"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("resize"),
        signature: cstr!("ouu"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_max_size"),
        signature: cstr!("ii"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_min_size"),
        signature: cstr!("ii"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_maximized"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("unset_maximized"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_fullscreen"),
        signature: cstr!("?o"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("unset_fullscreen"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("set_minimized"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
];
static XDG_TOPLEVEL_EVENTS: [WlMessage; 4] = [
    WlMessage {
        name: cstr!("configure"),
        signature: cstr!("iia"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("close"),
        signature: cstr!(""),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("configure_bounds"),
        signature: cstr!("ii"),
        types: NULL_TYPES.0.as_ptr(),
    },
    WlMessage {
        name: cstr!("wm_capabilities"),
        signature: cstr!("a"),
        types: NULL_TYPES.0.as_ptr(),
    },
];
static XDG_TOPLEVEL_INTERFACE: WlInterface = WlInterface {
    name: cstr!("xdg_toplevel"),
    version: 6,
    method_count: 14,
    methods: XDG_TOPLEVEL_METHODS.as_ptr(),
    event_count: 4,
    events: XDG_TOPLEVEL_EVENTS.as_ptr(),
};

// Opcodes.
const WL_DISPLAY_GET_REGISTRY: u32 = 1;
const WL_REGISTRY_BIND: u32 = 0;
const WL_COMPOSITOR_CREATE_SURFACE: u32 = 0;
const WL_SURFACE_DESTROY: u32 = 0;
const WL_SURFACE_FRAME: u32 = 3;
const WL_SURFACE_COMMIT: u32 = 6;
const XDG_WM_BASE_GET_XDG_SURFACE: u32 = 2;
const XDG_WM_BASE_PONG: u32 = 3;
const XDG_SURFACE_GET_TOPLEVEL: u32 = 1;
const XDG_SURFACE_ACK_CONFIGURE: u32 = 4;
const XDG_TOPLEVEL_DESTROY: u32 = 0;
const XDG_TOPLEVEL_SET_TITLE: u32 = 2;
const XDG_TOPLEVEL_SET_APP_ID: u32 = 3;

type WlProxy = c_void;

struct LibWayland {
    _handle: *mut c_void,
    display_connect: unsafe extern "C" fn(*const c_char) -> *mut WlProxy,
    display_disconnect: unsafe extern "C" fn(*mut WlProxy),
    display_roundtrip: unsafe extern "C" fn(*mut WlProxy) -> c_int,
    display_dispatch_pending: unsafe extern "C" fn(*mut WlProxy) -> c_int,
    display_flush: unsafe extern "C" fn(*mut WlProxy) -> c_int,
    display_get_fd: unsafe extern "C" fn(*mut WlProxy) -> c_int,
    display_prepare_read: unsafe extern "C" fn(*mut WlProxy) -> c_int,
    display_read_events: unsafe extern "C" fn(*mut WlProxy) -> c_int,
    display_cancel_read: unsafe extern "C" fn(*mut WlProxy),
    proxy_marshal_flags:
        unsafe extern "C" fn(*mut WlProxy, u32, *const WlInterface, u32, u32, ...) -> *mut WlProxy,
    proxy_add_listener: unsafe extern "C" fn(*mut WlProxy, *mut *mut c_void, *mut c_void) -> c_int,
    proxy_destroy: unsafe extern "C" fn(*mut WlProxy),
}

unsafe impl Send for LibWayland {}

fn dlopen_first(names: &[&str]) -> Result<*mut c_void, String> {
    for name in names {
        let cname = CString::new(*name).unwrap();
        let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            return Ok(handle);
        }
    }
    Err(format!(
        "libwayland-client not found ({})",
        names.join(", ")
    ))
}

fn dlsym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("libwayland-client missing {name}"));
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

impl LibWayland {
    fn load() -> Result<Self, String> {
        let handle = dlopen_first(&["libwayland-client.so.0", "libwayland-client.so"])?;
        Ok(LibWayland {
            _handle: handle,
            display_connect: dlsym(handle, "wl_display_connect")?,
            display_disconnect: dlsym(handle, "wl_display_disconnect")?,
            display_roundtrip: dlsym(handle, "wl_display_roundtrip")?,
            display_dispatch_pending: dlsym(handle, "wl_display_dispatch_pending")?,
            display_flush: dlsym(handle, "wl_display_flush")?,
            display_get_fd: dlsym(handle, "wl_display_get_fd")?,
            display_prepare_read: dlsym(handle, "wl_display_prepare_read")?,
            display_read_events: dlsym(handle, "wl_display_read_events")?,
            display_cancel_read: dlsym(handle, "wl_display_cancel_read")?,
            proxy_marshal_flags: dlsym(handle, "wl_proxy_marshal_flags")?,
            proxy_add_listener: dlsym(handle, "wl_proxy_add_listener")?,
            proxy_destroy: dlsym(handle, "wl_proxy_destroy")?,
        })
    }
}

/// Shared state written by Wayland event callbacks.
#[derive(Default)]
struct Shared {
    compositor_name: AtomicI32,
    compositor_version: AtomicI32,
    wm_base_name: AtomicI32,
    wm_base_version: AtomicI32,
    configure_serial: AtomicI32,
    configured: AtomicBool,
    width: AtomicI32,
    height: AtomicI32,
    closed: AtomicBool,
    frame_done: AtomicBool,
    ping_serial: AtomicI32,
}

extern "C" fn on_global(
    data: *mut c_void,
    _registry: *mut WlProxy,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    let shared = unsafe { &*(data as *const Shared) };
    let iface = unsafe { std::ffi::CStr::from_ptr(interface) }.to_string_lossy();
    match iface.as_ref() {
        "wl_compositor" => {
            shared.compositor_name.store(name as i32, Ordering::SeqCst);
            shared
                .compositor_version
                .store(version.min(6) as i32, Ordering::SeqCst);
        }
        "xdg_wm_base" => {
            shared.wm_base_name.store(name as i32, Ordering::SeqCst);
            shared
                .wm_base_version
                .store(version.min(6) as i32, Ordering::SeqCst);
        }
        _ => {}
    }
}
extern "C" fn on_global_remove(_data: *mut c_void, _registry: *mut WlProxy, _name: u32) {}
extern "C" fn on_ping(data: *mut c_void, _wm_base: *mut WlProxy, serial: u32) {
    let shared = unsafe { &*(data as *const Shared) };
    shared.ping_serial.store(serial as i32, Ordering::SeqCst);
}
extern "C" fn on_xdg_surface_configure(data: *mut c_void, _surface: *mut WlProxy, serial: u32) {
    let shared = unsafe { &*(data as *const Shared) };
    shared
        .configure_serial
        .store(serial as i32, Ordering::SeqCst);
    shared.configured.store(true, Ordering::SeqCst);
}
#[repr(C)]
struct WlArray {
    size: usize,
    alloc: usize,
    data: *mut c_void,
}
extern "C" fn on_toplevel_configure(
    data: *mut c_void,
    _toplevel: *mut WlProxy,
    width: i32,
    height: i32,
    _states: *mut WlArray,
) {
    let shared = unsafe { &*(data as *const Shared) };
    if width > 0 && height > 0 {
        shared.width.store(width, Ordering::SeqCst);
        shared.height.store(height, Ordering::SeqCst);
    }
}
extern "C" fn on_toplevel_close(data: *mut c_void, _toplevel: *mut WlProxy) {
    let shared = unsafe { &*(data as *const Shared) };
    shared.closed.store(true, Ordering::SeqCst);
}
extern "C" fn on_toplevel_bounds(_data: *mut c_void, _toplevel: *mut WlProxy, _w: i32, _h: i32) {}
extern "C" fn on_toplevel_capabilities(
    _data: *mut c_void,
    _toplevel: *mut WlProxy,
    _caps: *mut WlArray,
) {
}
extern "C" fn on_frame_done(data: *mut c_void, callback: *mut WlProxy, _time: u32) {
    let shared = unsafe { &*(data as *const Shared) };
    shared.frame_done.store(true, Ordering::SeqCst);
    // wl_callback is one-shot; the proxy destroy needs the lib,
    // stashed in a thread-local by the owner before dispatch.
    LIB.with(|lib| {
        if let Some(lib) = lib.borrow().as_ref() {
            unsafe { (lib.proxy_destroy)(callback) };
        }
    });
}
extern "C" fn on_surface_enter(_d: *mut c_void, _s: *mut WlProxy, _o: *mut WlProxy) {}
extern "C" fn on_surface_leave(_d: *mut c_void, _s: *mut WlProxy, _o: *mut WlProxy) {}
extern "C" fn on_surface_scale(_d: *mut c_void, _s: *mut WlProxy, _v: i32) {}
extern "C" fn on_surface_transform(_d: *mut c_void, _s: *mut WlProxy, _v: u32) {}

thread_local! {
    static LIB: std::cell::RefCell<Option<Arc<LibWayland>>> =
        const { std::cell::RefCell::new(None) };
}

/// A live Wayland toplevel + wgpu surface for direct present.
pub struct WaylandPresent {
    lib: Arc<LibWayland>,
    display: *mut WlProxy,
    registry: *mut WlProxy,
    compositor: *mut WlProxy,
    wm_base: *mut WlProxy,
    surface: *mut WlProxy,
    xdg_surface: *mut WlProxy,
    toplevel: *mut WlProxy,
    shared: Arc<Shared>,
    pub width: u32,
    pub height: u32,
    last_acked_serial: i32,
    // Listener tables must outlive the proxies.
    _listeners: Vec<Box<[*mut c_void; 4]>>,
}

// The daemon drives presentation from one thread; pointers are
// only touched there.
unsafe impl Send for WaylandPresent {}

impl WaylandPresent {
    /// Connect, bind, create the toplevel, wait for the first
    /// configure. Err (labeled) when presentation is
    /// unavailable — caller stays on SHM.
    pub fn connect(app_id: &str, title: &str, width: u32, height: u32) -> Result<Self, String> {
        if std::env::var_os("WAYLAND_DISPLAY").is_none()
            && std::env::var_os("SEVYN_WAYLAND_DISPLAY").is_none()
        {
            return Err("WAYLAND_DISPLAY not set (no compositor socket)".into());
        }
        let lib = Arc::new(LibWayland::load()?);
        LIB.with(|slot| *slot.borrow_mut() = Some(lib.clone()));
        let display_name = std::env::var("SEVYN_WAYLAND_DISPLAY")
            .ok()
            .and_then(|v| CString::new(v).ok());
        let display = unsafe {
            (lib.display_connect)(
                display_name
                    .as_ref()
                    .map(|s| s.as_ptr())
                    .unwrap_or(std::ptr::null()),
            )
        };
        if display.is_null() {
            return Err("wl_display_connect failed".into());
        }
        let shared = Arc::new(Shared {
            compositor_name: AtomicI32::new(-1),
            wm_base_name: AtomicI32::new(-1),
            ping_serial: AtomicI32::new(-1),
            configure_serial: AtomicI32::new(-1),
            width: AtomicI32::new(width as i32),
            height: AtomicI32::new(height as i32),
            ..Default::default()
        });
        let mut listeners: Vec<Box<[*mut c_void; 4]>> = Vec::new();
        let mut add_listener = |lib: &LibWayland,
                                proxy: *mut WlProxy,
                                fns: [*mut c_void; 4],
                                shared: &Arc<Shared>|
         -> Result<(), String> {
            let table = Box::new(fns);
            let rc = unsafe {
                (lib.proxy_add_listener)(
                    proxy,
                    table.as_ptr() as *mut *mut c_void,
                    Arc::as_ptr(shared) as *mut c_void,
                )
            };
            if rc != 0 {
                return Err("wl_proxy_add_listener failed".into());
            }
            listeners.push(table);
            Ok(())
        };
        unsafe {
            let registry = (lib.proxy_marshal_flags)(
                display,
                WL_DISPLAY_GET_REGISTRY,
                &WL_REGISTRY_INTERFACE,
                1,
                0,
                std::ptr::null::<c_void>(),
            );
            if registry.is_null() {
                (lib.display_disconnect)(display);
                return Err("wl_display.get_registry failed".into());
            }
            add_listener(
                &lib,
                registry,
                [
                    on_global as *mut c_void,
                    on_global_remove as *mut c_void,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ],
                &shared,
            )?;
            (lib.display_roundtrip)(display);
            let compositor_name = shared.compositor_name.load(Ordering::SeqCst);
            let wm_base_name = shared.wm_base_name.load(Ordering::SeqCst);
            if compositor_name < 0 || wm_base_name < 0 {
                (lib.display_disconnect)(display);
                return Err(format!(
                    "compositor globals missing (wl_compositor={compositor_name}, xdg_wm_base={wm_base_name})"
                ));
            }
            let compositor = (lib.proxy_marshal_flags)(
                registry,
                WL_REGISTRY_BIND,
                &WL_COMPOSITOR_INTERFACE,
                shared.compositor_version.load(Ordering::SeqCst) as u32,
                0,
                compositor_name as u32,
                cstr!("wl_compositor"),
                shared.compositor_version.load(Ordering::SeqCst) as u32,
                std::ptr::null::<c_void>(),
            );
            let wm_base = (lib.proxy_marshal_flags)(
                registry,
                WL_REGISTRY_BIND,
                &XDG_WM_BASE_INTERFACE,
                shared.wm_base_version.load(Ordering::SeqCst) as u32,
                0,
                wm_base_name as u32,
                cstr!("xdg_wm_base"),
                shared.wm_base_version.load(Ordering::SeqCst) as u32,
                std::ptr::null::<c_void>(),
            );
            if compositor.is_null() || wm_base.is_null() {
                (lib.display_disconnect)(display);
                return Err("binding wl_compositor/xdg_wm_base failed".into());
            }
            add_listener(
                &lib,
                wm_base,
                [
                    on_ping as *mut c_void,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ],
                &shared,
            )?;
            let surface = (lib.proxy_marshal_flags)(
                compositor,
                WL_COMPOSITOR_CREATE_SURFACE,
                &WL_SURFACE_INTERFACE,
                shared.compositor_version.load(Ordering::SeqCst) as u32,
                0,
                std::ptr::null::<c_void>(),
            );
            add_listener(
                &lib,
                surface,
                [
                    on_surface_enter as *mut c_void,
                    on_surface_leave as *mut c_void,
                    on_surface_scale as *mut c_void,
                    on_surface_transform as *mut c_void,
                ],
                &shared,
            )?;
            let xdg_surface = (lib.proxy_marshal_flags)(
                wm_base,
                XDG_WM_BASE_GET_XDG_SURFACE,
                &XDG_SURFACE_INTERFACE,
                shared.wm_base_version.load(Ordering::SeqCst) as u32,
                0,
                std::ptr::null::<c_void>(),
                surface,
            );
            add_listener(
                &lib,
                xdg_surface,
                [
                    on_xdg_surface_configure as *mut c_void,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ],
                &shared,
            )?;
            let toplevel = (lib.proxy_marshal_flags)(
                xdg_surface,
                XDG_SURFACE_GET_TOPLEVEL,
                &XDG_TOPLEVEL_INTERFACE,
                shared.wm_base_version.load(Ordering::SeqCst) as u32,
                0,
                std::ptr::null::<c_void>(),
            );
            add_listener(
                &lib,
                toplevel,
                [
                    on_toplevel_configure as *mut c_void,
                    on_toplevel_close as *mut c_void,
                    on_toplevel_bounds as *mut c_void,
                    on_toplevel_capabilities as *mut c_void,
                ],
                &shared,
            )?;
            let title_c = CString::new(title).unwrap_or_default();
            let app_id_c = CString::new(app_id).unwrap_or_default();
            (lib.proxy_marshal_flags)(
                toplevel,
                XDG_TOPLEVEL_SET_TITLE,
                std::ptr::null(),
                1,
                0,
                title_c.as_ptr(),
            );
            (lib.proxy_marshal_flags)(
                toplevel,
                XDG_TOPLEVEL_SET_APP_ID,
                std::ptr::null(),
                1,
                0,
                app_id_c.as_ptr(),
            );
            (lib.proxy_marshal_flags)(surface, WL_SURFACE_COMMIT, std::ptr::null(), 1, 0);
            (lib.display_flush)(display);
            // Wait for the initial configure (bounded).
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while !shared.configured.load(Ordering::SeqCst) {
                if std::time::Instant::now() > deadline {
                    (lib.display_disconnect)(display);
                    return Err("timed out waiting for xdg configure".into());
                }
                dispatch_blocking(&lib, display, 100);
            }
            let serial = shared.configure_serial.load(Ordering::SeqCst);
            (lib.proxy_marshal_flags)(
                xdg_surface,
                XDG_SURFACE_ACK_CONFIGURE,
                std::ptr::null(),
                1,
                0,
                serial as u32,
            );
            (lib.display_flush)(display);
            Ok(WaylandPresent {
                width: shared.width.load(Ordering::SeqCst).max(1) as u32,
                height: shared.height.load(Ordering::SeqCst).max(1) as u32,
                last_acked_serial: serial,
                lib,
                display,
                registry,
                compositor,
                wm_base,
                surface,
                xdg_surface,
                toplevel,
                shared,
                _listeners: listeners,
            })
        }
    }

    /// Create the wgpu surface on this toplevel. The instance
    /// must be the same one the renderer device came from.
    pub fn create_wgpu_surface(
        &self,
        instance: &wgpu::Instance,
    ) -> Result<wgpu::Surface<'static>, String> {
        let display_handle = wgpu::rwh::WaylandDisplayHandle::new(
            NonNull::new(self.display).ok_or("null wl_display")?,
        );
        let window_handle = wgpu::rwh::WaylandWindowHandle::new(
            NonNull::new(self.surface).ok_or("null wl_surface")?,
        );
        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: wgpu::rwh::RawDisplayHandle::Wayland(display_handle),
            raw_window_handle: wgpu::rwh::RawWindowHandle::Wayland(window_handle),
        };
        unsafe { instance.create_surface_unsafe(target) }
            .map_err(|e| format!("wgpu surface creation failed: {e}"))
    }

    /// Pump Wayland events without blocking long. Returns
    /// Some((w,h)) when a configure changed the size (caller
    /// reconfigures the swapchain), None otherwise. Also acks
    /// configures, answers pings, tracks close/frame-done.
    pub fn poll(&mut self) -> Option<(u32, u32)> {
        dispatch_blocking(&self.lib, self.display, 0);
        self.after_dispatch()
    }

    /// Block up to `timeout_ms` for the frame callback (vsync
    /// pacing). Returns true when the compositor signalled the
    /// previous frame was presented.
    pub fn wait_frame(&mut self, timeout_ms: i32) -> bool {
        let deadline =
            std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms.max(0) as u64);
        loop {
            if self.shared.frame_done.swap(false, Ordering::SeqCst) {
                self.after_dispatch();
                return true;
            }
            if std::time::Instant::now() >= deadline {
                self.after_dispatch();
                return false;
            }
            dispatch_blocking(&self.lib, self.display, 16);
        }
    }

    fn after_dispatch(&mut self) -> Option<(u32, u32)> {
        let ping = self.shared.ping_serial.swap(-1, Ordering::SeqCst);
        if ping >= 0 {
            unsafe {
                (self.lib.proxy_marshal_flags)(
                    self.wm_base,
                    XDG_WM_BASE_PONG,
                    std::ptr::null(),
                    1,
                    0,
                    ping as u32,
                );
            }
        }
        let serial = self.shared.configure_serial.load(Ordering::SeqCst);
        let mut resized = None;
        if serial >= 0 && serial != self.last_acked_serial {
            self.last_acked_serial = serial;
            unsafe {
                (self.lib.proxy_marshal_flags)(
                    self.xdg_surface,
                    XDG_SURFACE_ACK_CONFIGURE,
                    std::ptr::null(),
                    1,
                    0,
                    serial as u32,
                );
            }
            let w = self.shared.width.load(Ordering::SeqCst).max(1) as u32;
            let h = self.shared.height.load(Ordering::SeqCst).max(1) as u32;
            if (w, h) != (self.width, self.height) {
                self.width = w;
                self.height = h;
                resized = Some((w, h));
            }
        }
        unsafe { (self.lib.display_flush)(self.display) };
        resized
    }

    /// Request a frame callback for the next commit (call
    /// before presenting; wait_frame collects it).
    pub fn request_frame_callback(&mut self) {
        self.shared.frame_done.store(false, Ordering::SeqCst);
        let mut table = Box::new([
            on_frame_done as *mut c_void,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ]);
        unsafe {
            let callback = (self.lib.proxy_marshal_flags)(
                self.surface,
                WL_SURFACE_FRAME,
                &WL_CALLBACK_INTERFACE,
                1,
                0,
                std::ptr::null::<c_void>(),
            );
            if !callback.is_null() {
                (self.lib.proxy_add_listener)(
                    callback,
                    table.as_mut_ptr() as *mut *mut c_void,
                    Arc::as_ptr(&self.shared) as *mut c_void,
                );
                // One-shot listener table: leak the small box
                // (freed with the process; bounded by frame
                // rate only if we kept it — instead keep the
                // last one and drop the previous after done).
                self._listeners.push(table);
                if self._listeners.len() > 8 {
                    self._listeners.drain(..4);
                }
            }
            (self.lib.display_flush)(self.display);
        }
    }

    pub fn closed(&self) -> bool {
        self.shared.closed.load(Ordering::SeqCst)
    }
}

impl Drop for WaylandPresent {
    fn drop(&mut self) {
        unsafe {
            (self.lib.proxy_marshal_flags)(
                self.toplevel,
                XDG_TOPLEVEL_DESTROY,
                std::ptr::null(),
                1,
                0,
            );
            (self.lib.proxy_destroy)(self.toplevel);
            (self.lib.proxy_destroy)(self.xdg_surface);
            (self.lib.proxy_marshal_flags)(
                self.surface,
                WL_SURFACE_DESTROY,
                std::ptr::null(),
                1,
                0,
            );
            (self.lib.proxy_destroy)(self.surface);
            (self.lib.proxy_destroy)(self.wm_base);
            (self.lib.proxy_destroy)(self.compositor);
            (self.lib.proxy_destroy)(self.registry);
            (self.lib.display_flush)(self.display);
            (self.lib.display_disconnect)(self.display);
        }
    }
}

/// Dispatch pending events, waiting up to timeout_ms for socket
/// activity (prepare_read/read_events pattern).
fn dispatch_blocking(lib: &LibWayland, display: *mut WlProxy, timeout_ms: i32) {
    unsafe {
        while (lib.display_prepare_read)(display) != 0 {
            (lib.display_dispatch_pending)(display);
        }
        (lib.display_flush)(display);
        let fd = (lib.display_get_fd)(display);
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = libc::poll(&mut pfd, 1, timeout_ms);
        if rc > 0 && pfd.revents & libc::POLLIN != 0 {
            (lib.display_read_events)(display);
        } else {
            (lib.display_cancel_read)(display);
        }
        (lib.display_dispatch_pending)(display);
    }
}
