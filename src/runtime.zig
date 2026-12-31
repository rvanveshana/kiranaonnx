//! Dynamic ONNX Runtime C-API Bridge (`runtime.zig`).
//! Loads official `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib` at runtime
//! via `OrtGetApiBase()` with optional DirectML / CUDA / CoreML EP probing, CPU fallback,
//! atomic runtime refcounting, thread-safe state access, and validated tensor binding.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("platform.zig");

pub const OsMutex = platform.OsMutex;
const DynHandle = platform.DynHandle;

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
const OrtCudaAppendFn = *const fn (opts: *OrtSessionOptions, device_id: c_int) callconv(.c) ?*OrtStatus;
const OrtCoreMlAppendFn = *const fn (opts: *OrtSessionOptions, coreml_flags: u32) callconv(.c) ?*OrtStatus;

// Official OrtApi v17+ / v14 function table indices (verified from Microsoft onnxruntime_c_api.h)
const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_SET_SESSION_EXECUTION_MODE: usize = 13;
const IDX_ENABLE_MEM_PATTERN: usize = 16;
const IDX_DISABLE_MEM_PATTERN: usize = 17;
const IDX_SET_GRAPH_OPT_LEVEL: usize = 23;
const IDX_SET_INTRA_OP_THREADS: usize = 24;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_TENSOR_ELEMENT_TYPE: usize = 60;
const IDX_GET_TENSOR_SHAPE_ELEM_COUNT: usize = 64;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_RELEASE_ENV: usize = 92;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_MEMORY_INFO: usize = 94;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;

const ORT_SEQUENTIAL: c_int = 0;

pub const MAX_RANK: usize = 8;

/// ONNXTensorElementDataType values matching Microsoft onnxruntime_c_api.h.
pub const DTYPE_FLOAT: u32 = 1;
pub const DTYPE_UINT8: u32 = 2;
pub const DTYPE_INT8: u32 = 3;
pub const DTYPE_UINT16: u32 = 4;
pub const DTYPE_INT16: u32 = 5;
pub const DTYPE_INT32: u32 = 6;
pub const DTYPE_INT64: u32 = 7;
pub const DTYPE_BOOL: u32 = 9;
pub const DTYPE_FLOAT16: u32 = 10;
pub const DTYPE_DOUBLE: u32 = 11;
pub const DTYPE_UINT32: u32 = 12;
pub const DTYPE_UINT64: u32 = 13;
pub const DTYPE_BFLOAT16: u32 = 16;

/// Returns the fixed byte width of a supported numeric/bool ONNX tensor element type.
pub fn dtypeByteSize(dtype: u32) !usize {
    return switch (dtype) {
        DTYPE_UINT8, DTYPE_INT8, DTYPE_BOOL => 1,
        DTYPE_UINT16, DTYPE_INT16, DTYPE_FLOAT16, DTYPE_BFLOAT16 => 2,
        DTYPE_FLOAT, DTYPE_INT32, DTYPE_UINT32 => 4,
        DTYPE_INT64, DTYPE_DOUBLE, DTYPE_UINT64 => 8,
        else => error.UnsupportedDtype,
    };
}

/// Parses a comma-separated tensor shape string into `out_shape`, rejecting empty,
/// non-integer, negative, or rank > 8 shapes.
pub fn parseShapeCsv(shape_csv: []const u8, out_shape: *[MAX_RANK]i64) !usize {
    const trimmed = std.mem.trim(u8, shape_csv, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidShape;

    var rank: usize = 0;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |tok| {
        const t = std.mem.trim(u8, tok, " \t\r\n");
        if (t.len == 0) return error.InvalidShape;
        if (rank >= MAX_RANK) return error.InvalidShape;
        const dim = std.fmt.parseInt(i64, t, 10) catch return error.InvalidShape;
        if (dim < 0) return error.InvalidShape;
        out_shape[rank] = dim;
        rank += 1;
    }
    if (rank == 0) return error.InvalidShape;
    return rank;
}

/// Computes `product(shape) * dtypeByteSize(dtype)` with full integer overflow checking.
pub fn computeTensorByteLen(shape: []const i64, dtype: u32) !usize {
    if (shape.len == 0 or shape.len > MAX_RANK) return error.InvalidShape;
    const elem_size = try dtypeByteSize(dtype);
    var elem_count: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.InvalidShape;
        const du = std.math.cast(usize, d) orelse return error.ShapeOverflow;
        elem_count = std.math.mul(usize, elem_count, du) catch return error.ShapeOverflow;
    }
    return std.math.mul(usize, elem_count, elem_size) catch return error.ShapeOverflow;
}

pub const Runtime = struct {
    allocator: std.mem.Allocator,
    mutex: OsMutex = .{},
    ref_count: std.atomic.Value(usize) = .init(1),
    active_sessions: std.atomic.Value(usize) = .init(0),
    closing: std.atomic.Value(bool) = .init(false),
    lib: ?DynHandle = null,
    api: ?[*]const ?*const anyopaque = null,
    env: ?*OrtEnv = null,
    mem_info: ?*OrtMemoryInfo = null,
    dml_append: ?OrtDmlAppendFn = null,
    cuda_append: ?OrtCudaAppendFn = null,
    coreml_append: ?OrtCoreMlAppendFn = null,
    intra_threads: i64 = 4,
    provider_name: [64]u8 = @splat(0),
    err_buf: [256]u8 = @splat(0),

    pub fn init(allocator: std.mem.Allocator, explicit_path: []const u8, intra_threads: i64) !*Runtime {
        const self = try allocator.create(Runtime);
        self.* = .{
            .allocator = allocator,
            .intra_threads = if (intra_threads > 0) intra_threads else 4,
        };
        self.setProvider("unavailable");

        const opened = platform.openOrtLibrary(allocator, explicit_path);
        if (opened == null) {
            self.setErr("onnxruntime shared library not found (set ONNXRUNTIME_LIB or place onnxruntime next to executable)");
            return self;
        }
        self.lib = opened;
        const get_base = self.lib.?.lookup(OrtGetApiBaseFn, "OrtGetApiBase") orelse {
            self.setErr("OrtGetApiBase symbol missing");
            return self;
        };
        const base = get_base();
        // Request API v17 (widely supported across ORT 1.17 -> 1.22+), fallback to v14
        const api_tbl = base.GetApi(17) orelse base.GetApi(14) orelse {
            self.setErr("unsupported ONNX Runtime API version");
            return self;
        };
        self.api = api_tbl;
        self.dml_append = self.lib.?.lookup(OrtDmlAppendFn, "OrtSessionOptionsAppendExecutionProvider_DML");
        self.cuda_append = self.lib.?.lookup(OrtCudaAppendFn, "OrtSessionOptionsAppendExecutionProvider_CUDA");
        self.coreml_append = self.lib.?.lookup(OrtCoreMlAppendFn, "OrtSessionOptionsAppendExecutionProvider_CoreML") orelse
            self.lib.?.lookup(OrtCoreMlAppendFn, "OrtAppendExecutionProvider_CoreML");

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

        // Only advertise a hardware EP after verifying that EP registration succeeds.
        self.setProvider("CPU");
        self.probeExecutionProvider();
        return self;
    }

    fn probeExecutionProvider(self: *Runtime) void {
        const api = self.api orelse return;
        const CreateOptsFn = *const fn (*?*OrtSessionOptions) callconv(.c) ?*OrtStatus;
        const RelOptsFn = *const fn (*OrtSessionOptions) callconv(.c) void;
        var opts: ?*OrtSessionOptions = null;
        if ((@as(CreateOptsFn, @ptrCast(@alignCast(api[IDX_CREATE_SESSION_OPTIONS].?))))(&opts)) |st| {
            self.captureStatus(st);
            return;
        }
        defer (@as(RelOptsFn, @ptrCast(@alignCast(api[IDX_RELEASE_SESSION_OPTIONS].?))))(opts.?);
        _ = self.configureExecutionProvider(opts.?);
    }

    /// Attempts to attach DirectML (Windows), CUDA, or CoreML to `opts` with clean CPU fallback.
    /// Sets `self.provider_name` strictly to the provider that succeeded.
    pub fn configureExecutionProvider(self: *Runtime, opts: *OrtSessionOptions) []const u8 {
        const api = self.api orelse {
            self.setProvider("CPU");
            return "CPU";
        };
        const SetExecModeFn = *const fn (*OrtSessionOptions, c_int) callconv(.c) ?*OrtStatus;
        const ToggleMemPatternFn = *const fn (*OrtSessionOptions) callconv(.c) ?*OrtStatus;

        if (builtin.os.tag == .windows) {
            if (self.dml_append) |append_dml| {
                if (api[IDX_DISABLE_MEM_PATTERN]) |p| {
                    if ((@as(ToggleMemPatternFn, @ptrCast(@alignCast(p))))(opts)) |st| self.captureStatus(st);
                }
                if (api[IDX_SET_SESSION_EXECUTION_MODE]) |p| {
                    if ((@as(SetExecModeFn, @ptrCast(@alignCast(p))))(opts, ORT_SEQUENTIAL)) |st| self.captureStatus(st);
                }
                if (append_dml(opts, 0)) |st| {
                    self.captureStatus(st);
                    if (api[IDX_ENABLE_MEM_PATTERN]) |p| {
                        if ((@as(ToggleMemPatternFn, @ptrCast(@alignCast(p))))(opts)) |st2| self.captureStatus(st2);
                    }
                } else {
                    self.setProvider("DirectML");
                    return "DirectML";
                }
            }
        }

        if (self.cuda_append) |append_cuda| {
            if (append_cuda(opts, 0)) |st| {
                self.captureStatus(st);
            } else {
                self.setProvider("CUDA");
                return "CUDA";
            }
        }

        if (builtin.os.tag == .macos) {
            if (self.coreml_append) |append_coreml| {
                if (append_coreml(opts, 0)) |st| {
                    self.captureStatus(st);
                } else {
                    self.setProvider("CoreML");
                    return "CoreML";
                }
            }
        }

        self.setProvider("CPU");
        return "CPU";
    }

    pub fn retainForSession(self: *Runtime) bool {
        if (self.closing.load(.acquire)) return false;
        _ = self.ref_count.fetchAdd(1, .acq_rel);
        if (self.closing.load(.acquire)) {
            self.release();
            return false;
        }
        _ = self.active_sessions.fetchAdd(1, .acq_rel);
        return true;
    }

    pub fn releaseFromSession(self: *Runtime) void {
        _ = self.active_sessions.fetchSub(1, .acq_rel);
        self.release();
    }

    pub fn activeSessionCount(self: *const Runtime) usize {
        return self.active_sessions.load(.acquire);
    }

    pub fn deinit(self: *Runtime) void {
        if (self.closing.swap(true, .acq_rel)) return;
        self.release();
    }

    fn release(self: *Runtime) void {
        if (self.ref_count.fetchSub(1, .acq_rel) != 1) return;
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
        self.mutex.deinit();
        self.allocator.destroy(self);
    }

    pub fn isAvailable(self: *const Runtime) bool {
        return !self.closing.load(.acquire) and self.api != null and self.env != null and self.mem_info != null;
    }

    pub fn setProvider(self: *Runtime, name: []const u8) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        const n = @min(name.len, self.provider_name.len - 1);
        @memcpy(self.provider_name[0..n], name[0..n]);
        self.provider_name[n] = 0;
    }

    pub fn setErr(self: *Runtime, msg: []const u8) void {
        self.mutex.lock();
        defer self.mutex.unlock();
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

pub const BoundInput = struct {
    name: [:0]u8,
    shape: [MAX_RANK]i64 = @splat(1),
    rank: usize = 0,
    dtype: u32 = DTYPE_FLOAT,
    bytes: []u8 = &.{},
};

const CachedOutput = struct {
    elem_count: i64 = 0,
    dtype: u32 = 0,
    bytes: []u8 = &.{},
};

pub const Session = struct {
    rt: *Runtime,
    raw: ?*OrtSession,
    mutex: OsMutex = .{},
    inputs: std.ArrayListUnmanaged(BoundInput) = .empty,
    outputs: std.ArrayListUnmanaged(CachedOutput) = .empty,
    last_out_len: i64 = 0,
    last_out_dtype: u32 = 0,

    /// Internal constructor used by tests to exercise Session validation & buffer reuse without ORT.
    pub fn initTestOnly(rt: *Runtime) !*Session {
        if (!rt.retainForSession()) return error.RuntimeClosed;
        errdefer rt.releaseFromSession();
        const sess = try rt.allocator.create(Session);
        sess.* = .{ .rt = rt, .raw = null };
        return sess;
    }

    pub fn load(rt: *Runtime, model_path: []const u8) !*Session {
        if (!rt.isAvailable()) return error.RuntimeUnavailable;
        if (!rt.retainForSession()) return error.RuntimeClosed;
        errdefer rt.releaseFromSession();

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

        _ = rt.configureExecutionProvider(opts.?);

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

        const rel_sess: *const fn (*OrtSession) callconv(.c) void = @ptrCast(@alignCast(api[IDX_RELEASE_SESSION].?));
        errdefer if (raw_sess) |rs| rel_sess(rs);

        const sess = try rt.allocator.create(Session);
        sess.* = .{ .rt = rt, .raw = raw_sess.? };
        return sess;
    }

    fn clearOutputsLocked(self: *Session) void {
        for (self.outputs.items) |*out| {
            if (out.bytes.len > 0) self.rt.allocator.free(out.bytes);
        }
        self.outputs.clearRetainingCapacity();
    }

    pub fn deinit(self: *Session) void {
        const rt = self.rt;
        self.mutex.lock();
        for (self.inputs.items) |*in| {
            rt.allocator.free(in.name);
            if (in.bytes.len > 0) rt.allocator.free(in.bytes);
        }
        self.inputs.deinit(rt.allocator);
        self.clearOutputsLocked();
        self.outputs.deinit(rt.allocator);
        if (self.raw) |rs| {
            if (rt.api) |api| {
                (@as(*const fn (*OrtSession) callconv(.c) void, @ptrCast(@alignCast(api[IDX_RELEASE_SESSION].?))))(rs);
            }
            self.raw = null;
        }
        self.mutex.unlock();
        self.mutex.deinit();
        rt.allocator.destroy(self);
        rt.releaseFromSession();
    }

    fn findOrCreateInputLocked(self: *Session, name: []const u8) !*BoundInput {
        if (name.len == 0) return error.InvalidInputName;
        for (self.inputs.items) |*in| {
            if (std.mem.eql(u8, in.name, name)) return in;
        }
        const z = try self.rt.allocator.allocSentinel(u8, name.len, 0);
        errdefer self.rt.allocator.free(z);
        @memcpy(z[0..name.len], name);
        try self.inputs.append(self.rt.allocator, .{ .name = z });
        return &self.inputs.items[self.inputs.items.len - 1];
    }

    pub fn setInputShape(self: *Session, name: []const u8, shape_csv: []const u8) !void {
        var parsed: [MAX_RANK]i64 = @splat(1);
        const rank = try parseShapeCsv(shape_csv, &parsed);

        self.mutex.lock();
        defer self.mutex.unlock();
        const in = try self.findOrCreateInputLocked(name);
        in.shape = parsed;
        in.rank = rank;
    }

    /// Binds raw input bytes without per-call heap churn (reusing `in.bytes` when length matches)
    /// and without OOM double-free (allocating the replacement buffer before freeing the old one).
    pub fn bindBytes(self: *Session, name: []const u8, dtype: u32, data: []const u8) !void {
        _ = try dtypeByteSize(dtype);

        self.mutex.lock();
        defer self.mutex.unlock();
        const in = try self.findOrCreateInputLocked(name);
        if (data.len == 0) {
            if (in.bytes.len > 0) {
                self.rt.allocator.free(in.bytes);
                in.bytes = &.{};
            }
            in.dtype = dtype;
            return;
        }
        if (in.bytes.len == data.len) {
            @memcpy(in.bytes, data);
            in.dtype = dtype;
            return;
        }
        const new_copy = try self.rt.allocator.dupe(u8, data);
        if (in.bytes.len > 0) self.rt.allocator.free(in.bytes);
        in.bytes = new_copy;
        in.dtype = dtype;
    }

    fn buildInputTensorsLocked(
        self: *Session,
        api: [*]const ?*const anyopaque,
        in_names: [][*:0]const u8,
        in_vals: []?*OrtValue,
    ) !usize {
        const CreateTensorFn = *const fn (*OrtMemoryInfo, *anyopaque, usize, [*]const i64, usize, u32, *?*OrtValue) callconv(.c) ?*OrtStatus;
        const create_tensor: CreateTensorFn = @ptrCast(@alignCast(api[IDX_CREATE_TENSOR_WITH_DATA].?));

        var created: usize = 0;
        for (self.inputs.items, 0..) |*in, i| {
            in_names[i] = in.name.ptr;
            if (in.rank == 0) return error.InvalidInput;
            const required_bytes = computeTensorByteLen(in.shape[0..in.rank], in.dtype) catch return error.InvalidInput;
            if (required_bytes == 0 or required_bytes > in.bytes.len) return error.BufferTooSmall;

            var val: ?*OrtValue = null;
            if (create_tensor(self.rt.mem_info.?, @ptrCast(in.bytes.ptr), required_bytes, &in.shape, in.rank, in.dtype, &val)) |st| {
                self.rt.captureStatus(st);
                return error.TensorCreateFailed;
            }
            in_vals[i] = val;
            created += 1;
        }
        return created;
    }

    fn extractOutputTensor(
        self: *Session,
        api: [*]const ?*const anyopaque,
        ov: *OrtValue,
    ) !struct { ptr: ?[*]const u8, total_bytes: usize, elem_count: usize, elem_type: u32 } {
        var info: ?*anyopaque = null;
        const GetInfoFn = *const fn (*OrtValue, *?*anyopaque) callconv(.c) ?*OrtStatus;
        if ((@as(GetInfoFn, @ptrCast(@alignCast(api[IDX_GET_TENSOR_TYPE_AND_SHAPE].?))))(ov, &info)) |st| {
            self.rt.captureStatus(st);
            return error.OutputReadFailed;
        }
        defer (@as(*const fn (*anyopaque) callconv(.c) void, @ptrCast(@alignCast(api[IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO].?))))(info.?);

        var elem_type: u32 = 0;
        const GetTypeFn = *const fn (*anyopaque, *u32) callconv(.c) ?*OrtStatus;
        if ((@as(GetTypeFn, @ptrCast(@alignCast(api[IDX_GET_TENSOR_ELEMENT_TYPE].?))))(info.?, &elem_type)) |st| {
            self.rt.captureStatus(st);
            return error.OutputReadFailed;
        }
        const elem_size = dtypeByteSize(elem_type) catch {
            self.rt.setErr("unsupported ONNX output tensor element dtype");
            return error.UnsupportedDtype;
        };

        var elem_count: usize = 0;
        const GetCountFn = *const fn (*anyopaque, *usize) callconv(.c) ?*OrtStatus;
        if ((@as(GetCountFn, @ptrCast(@alignCast(api[IDX_GET_TENSOR_SHAPE_ELEM_COUNT].?))))(info.?, &elem_count)) |st| {
            self.rt.captureStatus(st);
            return error.OutputReadFailed;
        }
        const total_bytes = std.math.mul(usize, elem_count, elem_size) catch {
            self.rt.setErr("ONNX output tensor byte size overflow");
            return error.OutputReadFailed;
        };

        var data_ptr: ?*anyopaque = null;
        const GetDataFn = *const fn (*OrtValue, *?*anyopaque) callconv(.c) ?*OrtStatus;
        if ((@as(GetDataFn, @ptrCast(@alignCast(api[IDX_GET_TENSOR_MUTABLE_DATA].?))))(ov, &data_ptr)) |st| {
            self.rt.captureStatus(st);
            return error.OutputReadFailed;
        }
        return .{
            .ptr = if (data_ptr) |p| @ptrCast(p) else null,
            .total_bytes = total_bytes,
            .elem_count = elem_count,
            .elem_type = elem_type,
        };
    }

    pub fn run(self: *Session, output_name: [*:0]const u8, out_buf: []u8) !usize {
        self.mutex.lock();
        defer self.mutex.unlock();

        const api = self.rt.api orelse return error.RuntimeUnavailable;
        const raw_sess = self.raw orelse return error.RuntimeUnavailable;
        const n_in = self.inputs.items.len;
        if (n_in == 0) return error.NoInputs;

        const in_names = try self.rt.allocator.alloc([*:0]const u8, n_in);
        defer self.rt.allocator.free(in_names);
        const in_vals = try self.rt.allocator.alloc(?*OrtValue, n_in);
        defer self.rt.allocator.free(in_vals);
        @memset(in_vals, null);

        const RelValFn = *const fn (*OrtValue) callconv(.c) void;
        const rel_val: RelValFn = @ptrCast(@alignCast(api[IDX_RELEASE_VALUE].?));
        defer for (in_vals) |mv| if (mv) |v| rel_val(v);

        _ = try self.buildInputTensorsLocked(api, in_names, in_vals);

        const out_names = [_][*:0]const u8{output_name};
        var out_vals = [_]?*OrtValue{null};
        const RunFn = *const fn (*OrtSession, ?*OrtRunOptions, [*]const [*:0]const u8, [*]const ?*OrtValue, usize, [*]const [*:0]const u8, usize, [*]?*OrtValue) callconv(.c) ?*OrtStatus;
        const ort_run: RunFn = @ptrCast(@alignCast(api[IDX_RUN].?));
        if (ort_run(raw_sess, null, in_names.ptr, in_vals.ptr, n_in, &out_names, 1, &out_vals)) |st| {
            self.rt.captureStatus(st);
            return error.RunFailed;
        }
        const ov = out_vals[0] orelse return error.RunFailed;
        defer rel_val(ov);

        const info = try self.extractOutputTensor(api, ov);
        self.last_out_len = @intCast(info.elem_count);
        self.last_out_dtype = info.elem_type;

        const take = @min(info.total_bytes, out_buf.len);
        if (take > 0 and info.ptr != null) {
            @memcpy(out_buf[0..take], info.ptr.?[0..take]);
        }
        return take;
    }

    pub fn runMulti(self: *Session, output_names_csv: []const u8) !usize {
        self.mutex.lock();
        defer self.mutex.unlock();

        const api = self.rt.api orelse return error.RuntimeUnavailable;
        const raw_sess = self.raw orelse return error.RuntimeUnavailable;
        const n_in = self.inputs.items.len;
        if (n_in == 0) return error.NoInputs;

        var owned_names: std.ArrayListUnmanaged([:0]u8) = .empty;
        defer {
            for (owned_names.items) |s| self.rt.allocator.free(s);
            owned_names.deinit(self.rt.allocator);
        }
        var it = std.mem.splitScalar(u8, output_names_csv, ',');
        while (it.next()) |tok| {
            const t = std.mem.trim(u8, tok, " \t\r\n");
            if (t.len == 0) return error.InvalidOutputName;
            const z = try self.rt.allocator.allocSentinel(u8, t.len, 0);
            errdefer self.rt.allocator.free(z);
            @memcpy(z[0..t.len], t);
            try owned_names.append(self.rt.allocator, z);
        }
        const n_out = owned_names.items.len;
        if (n_out == 0) return error.InvalidOutputName;

        const out_names = try self.rt.allocator.alloc([*:0]const u8, n_out);
        defer self.rt.allocator.free(out_names);
        for (owned_names.items, 0..) |s, i| out_names[i] = s.ptr;

        const out_vals = try self.rt.allocator.alloc(?*OrtValue, n_out);
        defer self.rt.allocator.free(out_vals);
        @memset(out_vals, null);

        const in_names = try self.rt.allocator.alloc([*:0]const u8, n_in);
        defer self.rt.allocator.free(in_names);
        const in_vals = try self.rt.allocator.alloc(?*OrtValue, n_in);
        defer self.rt.allocator.free(in_vals);
        @memset(in_vals, null);

        const RelValFn = *const fn (*OrtValue) callconv(.c) void;
        const rel_val: RelValFn = @ptrCast(@alignCast(api[IDX_RELEASE_VALUE].?));
        defer for (in_vals) |mv| if (mv) |v| rel_val(v);
        defer for (out_vals) |mv| if (mv) |v| rel_val(v);

        _ = try self.buildInputTensorsLocked(api, in_names, in_vals);

        const RunFn = *const fn (*OrtSession, ?*OrtRunOptions, [*]const [*:0]const u8, [*]const ?*OrtValue, usize, [*]const [*:0]const u8, usize, [*]?*OrtValue) callconv(.c) ?*OrtStatus;
        const ort_run: RunFn = @ptrCast(@alignCast(api[IDX_RUN].?));
        if (ort_run(raw_sess, null, in_names.ptr, in_vals.ptr, n_in, out_names.ptr, n_out, out_vals.ptr)) |st| {
            self.rt.captureStatus(st);
            return error.RunFailed;
        }

        self.clearOutputsLocked();
        for (out_vals) |mv| {
            const ov = mv orelse return error.RunFailed;
            const info = try self.extractOutputTensor(api, ov);
            const copy: []u8 = if (info.total_bytes > 0 and info.ptr != null)
                try self.rt.allocator.dupe(u8, info.ptr.?[0..info.total_bytes])
            else
                &.{};
            errdefer if (copy.len > 0) self.rt.allocator.free(copy);
            try self.outputs.append(self.rt.allocator, .{
                .elem_count = @intCast(info.elem_count),
                .dtype = info.elem_type,
                .bytes = copy,
            });
        }
        if (self.outputs.items.len > 0) {
            self.last_out_len = self.outputs.items[0].elem_count;
            self.last_out_dtype = self.outputs.items[0].dtype;
        }
        return self.outputs.items.len;
    }

    pub fn outputLen(self: *Session, index: usize) !i64 {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (index >= self.outputs.items.len) return error.InvalidIndex;
        return self.outputs.items[index].elem_count;
    }

    pub fn outputDtype(self: *Session, index: usize) !u32 {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (index >= self.outputs.items.len) return error.InvalidIndex;
        return self.outputs.items[index].dtype;
    }

    pub fn readOutput(self: *Session, index: usize, out_buf: []u8) !usize {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (index >= self.outputs.items.len) return error.InvalidIndex;
        const cached = self.outputs.items[index];
        const take = @min(cached.bytes.len, out_buf.len);
        if (take > 0) @memcpy(out_buf[0..take], cached.bytes[0..take]);
        return take;
    }
};
