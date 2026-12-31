//! Cross-platform OS synchronization, dynamic library loading, and ORT library discovery (`platform.zig`).

const std = @import("std");
const builtin = @import("builtin");

/// Lightweight cross-platform OS mutex requiring no external runtime context.
pub const OsMutex = if (builtin.os.tag == .windows) struct {
    const SRWLOCK = extern struct { ptr: ?*anyopaque = null };
    extern "kernel32" fn AcquireSRWLockExclusive(lock: *SRWLOCK) callconv(.winapi) void;
    extern "kernel32" fn ReleaseSRWLockExclusive(lock: *SRWLOCK) callconv(.winapi) void;

    raw: SRWLOCK = .{},

    pub fn lock(self: *@This()) void {
        AcquireSRWLockExclusive(&self.raw);
    }
    pub fn unlock(self: *@This()) void {
        ReleaseSRWLockExclusive(&self.raw);
    }
    pub fn deinit(self: *@This()) void {
        _ = self;
    }
} else struct {
    raw: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

    pub fn lock(self: *@This()) void {
        _ = std.c.pthread_mutex_lock(&self.raw);
    }
    pub fn unlock(self: *@This()) void {
        _ = std.c.pthread_mutex_unlock(&self.raw);
    }
    pub fn deinit(self: *@This()) void {
        _ = std.c.pthread_mutex_destroy(&self.raw);
    }
};

/// Cross-platform dynamic shared library handle.
pub const DynHandle = if (builtin.os.tag == .windows) struct {
    h: *anyopaque,
    extern "kernel32" fn LoadLibraryW(lp: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(h: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(h: *anyopaque) callconv(.winapi) c_int;

    pub fn open(allocator: std.mem.Allocator, path: []const u8) ?@This() {
        const w = std.unicode.utf8ToUtf16LeAllocZ(allocator, path) catch return null;
        defer allocator.free(w);
        const raw = LoadLibraryW(w.ptr) orelse return null;
        return .{ .h = raw };
    }
    pub fn close(self: *@This()) void {
        _ = FreeLibrary(self.h);
    }
    pub fn lookup(self: *@This(), comptime T: type, name: [:0]const u8) ?T {
        const p = GetProcAddress(self.h, name.ptr) orelse return null;
        return @ptrCast(@alignCast(p));
    }
} else struct {
    lib: std.DynLib,

    pub fn open(_: std.mem.Allocator, path: []const u8) ?@This() {
        const l = std.DynLib.open(path) catch return null;
        return .{ .lib = l };
    }
    pub fn close(self: *@This()) void {
        self.lib.close();
    }
    pub fn lookup(self: *@This(), comptime T: type, name: [:0]const u8) ?T {
        return self.lib.lookup(T, name);
    }
};

const WinEnv = if (builtin.os.tag == .windows) struct {
    extern "kernel32" fn GetEnvironmentVariableW(
        lpName: [*:0]const u16,
        lpBuffer: ?[*]u16,
        nSize: u32,
    ) callconv(.winapi) u32;
    extern "kernel32" fn GetModuleFileNameW(
        hModule: ?*anyopaque,
        lpFilename: [*]u16,
        nSize: u32,
    ) callconv(.winapi) u32;
} else struct {};

const MacExe = if (builtin.os.tag == .macos) struct {
    extern "c" fn _NSGetExecutablePath(buf: [*]u8, bufsize: *u32) c_int;
} else struct {};

fn getEnvAlloc(allocator: std.mem.Allocator, name: [:0]const u8) ?[]u8 {
    if (builtin.os.tag == .windows) {
        const wname = std.unicode.utf8ToUtf16LeAllocZ(allocator, name) catch return null;
        defer allocator.free(wname);
        const needed = WinEnv.GetEnvironmentVariableW(wname.ptr, null, 0);
        if (needed == 0) return null;
        const wbuf = allocator.alloc(u16, needed) catch return null;
        defer allocator.free(wbuf);
        const got = WinEnv.GetEnvironmentVariableW(wname.ptr, wbuf.ptr, needed);
        if (got == 0 or got >= needed) return null;
        return std.unicode.utf16LeToUtf8Alloc(allocator, wbuf[0..got]) catch null;
    } else {
        const val = std.c.getenv(name.ptr) orelse return null;
        const slice = std.mem.span(val);
        if (slice.len == 0) return null;
        return allocator.dupe(u8, slice) catch null;
    }
}

fn getExeDirAlloc(allocator: std.mem.Allocator) ?[]u8 {
    if (builtin.os.tag == .windows) {
        var wbuf: [4096]u16 = undefined;
        const n = WinEnv.GetModuleFileNameW(null, &wbuf, @intCast(wbuf.len));
        if (n == 0 or n >= wbuf.len) return null;
        const full = std.unicode.utf16LeToUtf8Alloc(allocator, wbuf[0..n]) catch return null;
        defer allocator.free(full);
        const sep = std.mem.lastIndexOfAny(u8, full, "\\/") orelse return null;
        return allocator.dupe(u8, full[0..sep]) catch null;
    } else if (builtin.os.tag == .macos) {
        var buf: [4096]u8 = undefined;
        var sz: u32 = @intCast(buf.len);
        if (MacExe._NSGetExecutablePath(&buf, &sz) != 0) return null;
        const full = std.mem.sliceTo(&buf, 0);
        const sep = std.mem.lastIndexOfScalar(u8, full, '/') orelse return null;
        return allocator.dupe(u8, full[0..sep]) catch null;
    } else {
        var buf: [4096]u8 = undefined;
        const n = std.c.readlink("/proc/self/exe", &buf, buf.len);
        if (n <= 0) return null;
        const full = buf[0..@intCast(n)];
        const sep = std.mem.lastIndexOfScalar(u8, full, '/') orelse return null;
        return allocator.dupe(u8, full[0..sep]) catch null;
    }
}

/// Discovers and dynamically loads Microsoft's ONNX Runtime shared library across Windows, Linux, and macOS.
/// Search order: `explicit_path` -> `ONNXRUNTIME_LIB` env var -> executable directory -> OS default paths.
pub fn openOrtLibrary(allocator: std.mem.Allocator, explicit_path: []const u8) ?DynHandle {
    if (explicit_path.len > 0) {
        if (DynHandle.open(allocator, explicit_path)) |h| return h;
    }
    if (getEnvAlloc(allocator, "ONNXRUNTIME_LIB")) |env_path| {
        defer allocator.free(env_path);
        if (env_path.len > 0) {
            if (DynHandle.open(allocator, env_path)) |h| return h;
        }
    }

    const lib_name = switch (builtin.os.tag) {
        .windows => "onnxruntime.dll",
        .macos => "libonnxruntime.dylib",
        else => "libonnxruntime.so",
    };

    if (getExeDirAlloc(allocator)) |exe_dir| {
        defer allocator.free(exe_dir);
        const subdirs = [_][]const u8{ "", "/bin", "/lib", "/models" };
        for (subdirs) |sub| {
            const full = std.fmt.allocPrint(allocator, "{s}{s}/{s}", .{ exe_dir, sub, lib_name }) catch continue;
            defer allocator.free(full);
            if (DynHandle.open(allocator, full)) |h| return h;
        }
    }

    const defaults: []const []const u8 = if (builtin.os.tag == .windows)
        &.{ "onnxruntime.dll", "bin/onnxruntime.dll", "models/onnxruntime.dll" }
    else if (builtin.os.tag == .macos)
        &.{ "libonnxruntime.dylib", "/opt/homebrew/lib/libonnxruntime.dylib", "/usr/local/lib/libonnxruntime.dylib" }
    else
        &.{
            "libonnxruntime.so",
            "/usr/local/lib/libonnxruntime.so",
            "/usr/lib/libonnxruntime.so",
            "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
            "/usr/lib/aarch64-linux-gnu/libonnxruntime.so",
        };

    for (defaults) |cand| {
        if (DynHandle.open(allocator, cand)) |h| return h;
    }
    return null;
}
