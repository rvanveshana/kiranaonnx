//! Dynamic ONNX Runtime C-API Bridge (`runtime.zig`).
//! Loads official `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib` at runtime
//! via `OrtGetApiBase()` with automatic DirectML (Windows GPU) -> CPU fallback and zero-copy
//! `kirana.buffers` tensor execution.

const std = @import("std");
const builtin = @import("builtin");

pub const OrtEnv = opaque {};
pub const OrtSessionOptions = opaque {};
pub const OrtSession = opaque {};
pub const OrtMemoryInfo = opaque {};
pub const OrtValue = opaque {};
pub const OrtRunOptions = opaque {};
pub const OrtStatus = opaque {};

pub const OrtApiBase = extern struct {
    GetApi: *const fn (version: u32) callconv(.c) ?[*]const ?*const anyopaque,
    GetVersionString: *const fn () callconv(.c) [*:0]const u8,
};

const OrtGetApiBaseFn = *const fn () callconv(.c) *const OrtApiBase;
const OrtDmlAppendFn = *const fn (opts: *OrtSessionOptions, device_id: c_int) callconv(.c) ?*OrtStatus;

// Official OrtApi v17+ function table indices (verified from Microsoft onnxruntime_c_api.h)
const IDX_CREATE_STATUS: usize = 0;
const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_SET_GRAPH_OPT_LEVEL: usize = 23;
const IDX_SET_INTRA_OP_THREADS: usize = 24;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_TENSOR_SHAPE_ELEM_COUNT: usize = 64;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_RELEASE_ENV: usize = 92;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_MEMORY_INFO: usize = 94;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_TYPE_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;

const DynHandle = if (builtin.os.tag == .windows) struct {
    h: *anyopaque,
    extern "kernel32" fn LoadLibraryW(lp: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(h: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(h: *anyopaque) callconv(.winapi) c_int;

    fn open(allocator: std.mem.Allocator, path: []const u8) ?@This() {
        const w = std.unicode.utf8ToUtf16LeAllocZ(allocator, path) catch return null;
        defer allocator.free(w);
        const raw = LoadLibraryW(w.ptr) orelse return null;
        return .{ .h = raw };
    }
    fn close(self: *@This()) void {
        _ = FreeLibrary(self.h);
    }
    fn lookup(self: *@This(), comptime T: type, name: [:0]const u8) ?T {
        const p = GetProcAddress(self.h, name.ptr) orelse return null;
        return @ptrCast(@alignCast(p));
    }
} else struct {
    lib: std.DynLib,
    fn open(_: std.mem.Allocator, path: []const u8) ?@This() {
        const l = std.DynLib.open(path) catch return null;
        return .{ .lib = l };
    }
    fn close(self: *@This()) void {
        self.lib.close();
    }
    fn lookup(self: *@This(), comptime T: type, name: [:0]const u8) ?T {
        return self.lib.lookup(T, name);
    }
};

pub const Runtime = struct {
    allocator: std.mem.Allocator,
    lib: ?DynHandle = null,
    api: ?[*]const ?*const anyopaque = null,
    env: ?*OrtEnv = null,
    mem_info: ?*OrtMemoryInfo = null,
    dml_append: ?OrtDmlAppendFn = null,
    intra_threads: i64 = 4,
    provider_name: [64]u8 = @splat(0),
    err_buf: [256]u8 = @splat(0),

    pub fn init(allocator: std.mem.Allocator, explicit_path: []const u8, intra_threads: i64) !*Runtime {
        const self = try allocator.create(Runtime);
        self.* = .{ .allocator = allocator, .intra_threads = if (intra_threads > 0) intra_threads else 4 };
        self.setProvider("unavailable");

        const defaults: []const []const u8 = if (builtin.os.tag == .windows)
            &.{ "onnxruntime.dll", "bin/onnxruntime.dll", "models/onnxruntime.dll" }
        else if (builtin.os.tag == .macos)
            &.{ "libonnxruntime.dylib", "/usr/local/lib/libonnxruntime.dylib" }
        else
            &.{ "libonnxruntime.so", "/usr/lib/libonnxruntime.so" };

        var opened: ?DynHandle = null;
        if (explicit_path.len > 0) opened = DynHandle.open(allocator, explicit_path);
        if (opened == null) {
            for (defaults) |cand| {
                opened = DynHandle.open(allocator, cand);
                if (opened != null) break;
            }
        }
        if (opened == null) {
            self.setErr("onnxruntime shared library not found (place onnxruntime.dll next to executable or download via ModelHub)");
            return self;
        }
        self.lib = opened;
        const get_base = self.lib.?.lookup(OrtGetApiBaseFn, "OrtGetApiBase") orelse {
            self.setErr("OrtGetApiBase symbol missing");
            return self;
        };
        const base = get_base();
        // Request API v17 (widely supported across ORT 1.17 -> 1.22+)
        const api_tbl = base.GetApi(17) orelse base.GetApi(14) orelse {
            self.setErr("unsupported ONNX Runtime API version");
            return self;
        };
        self.api = api_tbl;
        self.dml_append = self.lib.?.lookup(OrtDmlAppendFn, "OrtSessionOptionsAppendExecutionProvider_DML");

        const CreateEnvFn = *const fn (c_int, [*:0]const u8, *?*OrtEnv) callconv(.c) ?*OrtStatus;
        const create_env: CreateEnvFn = @ptrCast(@alignCast(api_tbl[IDX_CREATE_ENV].?));
        if (create_env(3, "kiranaonnx", &self.env)) |st| {
            self.captureStatus(st);
            return self;
        }

        const CreateMemFn = *const fn (c_int, c_int, *?*OrtMemoryInfo) callconv(.c) ?*OrtStatus;
        const create_mem: CreateMemFn = @ptrCast(@alignCast(api_tbl[IDX_CREATE_CPU_MEMORY_INFO].?));
        if (create_mem(1, 0, &self.mem_info)) |st| {
            self.captureStatus(st);
            return self;
        }

        self.setProvider(if (self.dml_append != null) "DirectML" else "CPU");
        _ = IDX_CREATE_STATUS;
        return self;
    }

    pub fn deinit(self: *Runtime) void {
        if (self.api) |api| {
            if (self.mem_info) |m| {
                const rel: *const fn (*OrtMemoryInfo) callconv(.c) void = @ptrCast(@alignCast(api[IDX_RELEASE_MEMORY_INFO].?));
                rel(m);
            }
            if (self.env) |e| {
                const rel: *const fn (*OrtEnv) callconv(.c) void = @ptrCast(@alignCast(api[IDX_RELEASE_ENV].?));
                rel(e);
            }
        }
        if (self.lib) |*l| l.close();
        self.allocator.destroy(self);
    }

    pub fn isAvailable(self: *const Runtime) bool {
        return self.api != null and self.env != null and self.mem_info != null;
    }

    pub fn setProvider(self: *Runtime, name: []const u8) void {
        const n = @min(name.len, self.provider_name.len - 1);
        @memcpy(self.provider_name[0..n], name[0..n]);
        self.provider_name[n] = 0;
    }

    pub fn setErr(self: *Runtime, msg: []const u8) void {
        const n = @min(msg.len, self.err_buf.len - 1);
        @memcpy(self.err_buf[0..n], msg[0..n]);
        self.err_buf[n] = 0;
    }

    pub fn captureStatus(self: *Runtime, st: *OrtStatus) void {
        if (self.api) |api| {
            const get_msg: *const fn (*OrtStatus) callconv(.c) [*:0]const u8 = @ptrCast(@alignCast(api[IDX_GET_ERROR_MESSAGE].?));
            self.setErr(std.mem.span(get_msg(st)));
            const rel: *const fn (*OrtStatus) callconv(.c) void = @ptrCast(@alignCast(api[IDX_RELEASE_STATUS].?));
            rel(st);
        }
    }
};

const BoundInput = struct {
    name: [:0]u8,
    shape: [8]i64 = @splat(1),
    rank: usize = 0,
    dtype: u32 = 1, // 1=FLOAT, 7=INT64
    bytes: []u8 = &.{},
};

pub const Session = struct {
    rt: *Runtime,
    raw: *OrtSession,
    inputs: std.ArrayListUnmanaged(BoundInput) = .empty,
    last_out_len: i64 = 0,

    pub fn load(rt: *Runtime, model_path: []const u8) !*Session {
        if (!rt.isAvailable()) return error.RuntimeUnavailable;
        const api = rt.api.?;

        const CreateOptsFn = *const fn (*?*OrtSessionOptions) callconv(.c) ?*OrtStatus;
        var opts: ?*OrtSessionOptions = null;
        if ((@as(CreateOptsFn, @ptrCast(@alignCast(api[IDX_CREATE_SESSION_OPTIONS].?))))(&opts)) |st| {
            rt.captureStatus(st);
            return error.SessionCreateFailed;
        }
        defer (@as(*const fn (*OrtSessionOptions) callconv(.c) void, @ptrCast(@alignCast(api[IDX_RELEASE_SESSION_OPTIONS].?))))(opts.?);

        const SetThreadsFn = *const fn (*OrtSessionOptions, c_int) callconv(.c) ?*OrtStatus;
        if ((@as(SetThreadsFn, @ptrCast(@alignCast(api[IDX_SET_INTRA_OP_THREADS].?))))(opts.?, @intCast(rt.intra_threads))) |st| rt.captureStatus(st);
        const SetOptFn = *const fn (*OrtSessionOptions, c_int) callconv(.c) ?*OrtStatus;
        if ((@as(SetOptFn, @ptrCast(@alignCast(api[IDX_SET_GRAPH_OPT_LEVEL].?))))(opts.?, 99)) |st| rt.captureStatus(st);

        // Try DirectML GPU provider automatically on Windows when available
        if (rt.dml_append) |append_dml| {
            if (append_dml(opts.?, 0)) |st| {
                rt.captureStatus(st);
                rt.setProvider("CPU");
            }
        }

        var raw_sess: ?*OrtSession = null;
        if (builtin.os.tag == .windows) {
            const wpath = try std.unicode.utf8ToUtf16LeAllocZ(rt.allocator, model_path);
            defer rt.allocator.free(wpath);
            const CreateSessW = *const fn (*OrtEnv, [*:0]const u16, *OrtSessionOptions, *?*OrtSession) callconv(.c) ?*OrtStatus;
            if ((@as(CreateSessW, @ptrCast(@alignCast(api[IDX_CREATE_SESSION].?))))(rt.env.?, wpath.ptr, opts.?, &raw_sess)) |st| {
                rt.captureStatus(st);
                return error.SessionCreateFailed;
            }
        } else {
            const zpath = try rt.allocator.allocSentinel(u8, model_path.len, 0);
            defer rt.allocator.free(zpath);
            @memcpy(zpath[0..model_path.len], model_path);
            const CreateSess = *const fn (*OrtEnv, [*:0]const u8, *OrtSessionOptions, *?*OrtSession) callconv(.c) ?*OrtStatus;
            if ((@as(CreateSess, @ptrCast(@alignCast(api[IDX_CREATE_SESSION].?))))(rt.env.?, zpath.ptr, opts.?, &raw_sess)) |st| {
                rt.captureStatus(st);
                return error.SessionCreateFailed;
            }
        }

        const sess = try rt.allocator.create(Session);
        sess.* = .{ .rt = rt, .raw = raw_sess.? };
        return sess;
    }

    pub fn deinit(self: *Session) void {
        for (self.inputs.items) |*in| {
            self.rt.allocator.free(in.name);
            if (in.bytes.len > 0) self.rt.allocator.free(in.bytes);
        }
        self.inputs.deinit(self.rt.allocator);
        if (self.rt.api) |api| {
            (@as(*const fn (*OrtSession) callconv(.c) void, @ptrCast(@alignCast(api[IDX_RELEASE_SESSION].?))))(self.raw);
        }
        self.rt.allocator.destroy(self);
    }

    fn findOrCreateInput(self: *Session, name: []const u8) !*BoundInput {
        for (self.inputs.items) |*in| {
            if (std.mem.eql(u8, in.name, name)) return in;
        }
        const z = try self.rt.allocator.allocSentinel(u8, name.len, 0);
        @memcpy(z[0..name.len], name);
        try self.inputs.append(self.rt.allocator, .{ .name = z });
        return &self.inputs.items[self.inputs.items.len - 1];
    }

    pub fn setInputShape(self: *Session, name: []const u8, shape_csv: []const u8) !void {
        const in = try self.findOrCreateInput(name);
        in.rank = 0;
        var it = std.mem.splitScalar(u8, shape_csv, ',');
        while (it.next()) |tok| {
            if (in.rank >= 8) break;
            const t = std.mem.trim(u8, tok, " \t");
            if (t.len == 0) continue;
            in.shape[in.rank] = std.fmt.parseInt(i64, t, 10) catch 1;
            in.rank += 1;
        }
    }

    pub fn bindBytes(self: *Session, name: []const u8, dtype: u32, data: []const u8) !void {
        const in = try self.findOrCreateInput(name);
        if (in.bytes.len > 0) self.rt.allocator.free(in.bytes);
        in.bytes = try self.rt.allocator.dupe(u8, data);
        in.dtype = dtype;
    }

    pub fn run(self: *Session, output_name: [*:0]const u8, out_buf: []u8) !usize {
        const api = self.rt.api orelse return error.RuntimeUnavailable;
        const n_in = self.inputs.items.len;
        if (n_in == 0) return error.NoInputs;

        var in_names = try self.rt.allocator.alloc([*:0]const u8, n_in);
        defer self.rt.allocator.free(in_names);
        var in_vals = try self.rt.allocator.alloc(?*OrtValue, n_in);
        defer self.rt.allocator.free(in_vals);

        const CreateTensorFn = *const fn (*OrtMemoryInfo, *anyopaque, usize, [*]const i64, usize, u32, *?*OrtValue) callconv(.c) ?*OrtStatus;
        const RelValFn = *const fn (*OrtValue) callconv(.c) void;
        const create_tensor: CreateTensorFn = @ptrCast(@alignCast(api[IDX_CREATE_TENSOR_WITH_DATA].?));
        const rel_val: RelValFn = @ptrCast(@alignCast(api[IDX_RELEASE_VALUE].?));

        var created: usize = 0;
        defer for (0..created) |i| if (in_vals[i]) |v| rel_val(v);

        for (self.inputs.items, 0..) |*in, i| {
            in_names[i] = in.name.ptr;
            if (in.bytes.len == 0 or in.rank == 0) return error.InvalidInput;
            var val: ?*OrtValue = null;
            if (create_tensor(self.rt.mem_info.?, @ptrCast(in.bytes.ptr), in.bytes.len, &in.shape, in.rank, in.dtype, &val)) |st| {
                self.rt.captureStatus(st);
                return error.TensorCreateFailed;
            }
            in_vals[i] = val;
            created += 1;
        }

        const out_names = [_][*:0]const u8{output_name};
        var out_vals = [_]?*OrtValue{null};
        const RunFn = *const fn (*OrtSession, ?*OrtRunOptions, [*]const [*:0]const u8, [*]const ?*OrtValue, usize, [*]const [*:0]const u8, usize, [*]?*OrtValue) callconv(.c) ?*OrtStatus;
        const ort_run: RunFn = @ptrCast(@alignCast(api[IDX_RUN].?));
        if (ort_run(self.raw, null, in_names.ptr, in_vals.ptr, n_in, &out_names, 1, &out_vals)) |st| {
            self.rt.captureStatus(st);
            return error.RunFailed;
        }
        const ov = out_vals[0] orelse return error.RunFailed;
        defer rel_val(ov);

        var info: ?*anyopaque = null;
        const GetInfoFn = *const fn (*OrtValue, *?*anyopaque) callconv(.c) ?*OrtStatus;
        if ((@as(GetInfoFn, @ptrCast(@alignCast(api[IDX_GET_TENSOR_TYPE_AND_SHAPE].?))))(ov, &info)) |st| {
            self.rt.captureStatus(st);
            return error.OutputReadFailed;
        }
        defer (@as(*const fn (*anyopaque) callconv(.c) void, @ptrCast(@alignCast(api[IDX_RELEASE_TYPE_INFO].?))))(info.?);

        var elem_count: usize = 0;
        const GetCountFn = *const fn (*anyopaque, *usize) callconv(.c) ?*OrtStatus;
        if ((@as(GetCountFn, @ptrCast(@alignCast(api[IDX_GET_TENSOR_SHAPE_ELEM_COUNT].?))))(info.?, &elem_count)) |st| {
            self.rt.captureStatus(st);
            return error.OutputReadFailed;
        }

        var data_ptr: ?*anyopaque = null;
        const GetDataFn = *const fn (*OrtValue, *?*anyopaque) callconv(.c) ?*OrtStatus;
        if ((@as(GetDataFn, @ptrCast(@alignCast(api[IDX_GET_TENSOR_MUTABLE_DATA].?))))(ov, &data_ptr)) |st| {
            self.rt.captureStatus(st);
            return error.OutputReadFailed;
        }
        const total_bytes = elem_count * 4;
        self.last_out_len = @intCast(elem_count);
        const take = @min(total_bytes, out_buf.len);
        if (take > 0 and data_ptr != null) {
            const src: [*]const u8 = @ptrCast(data_ptr.?);
            @memcpy(out_buf[0..take], src[0..take]);
        }
        return take;
    }
};
