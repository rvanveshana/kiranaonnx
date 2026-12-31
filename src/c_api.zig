//! Exported C-ABI (`c_api.zig`) for KiranaONNX.
//! All pointer and C-string arguments are optional to prevent NULL-pointer segfaults.

const std = @import("std");
const core = @import("kiranaonnx_core");
const Runtime = core.runtime.Runtime;
const Session = core.runtime.Session;

const alloc = std.heap.c_allocator;

pub export fn konnx_version() [*:0]const u8 {
    return core.version;
}

pub export fn konnx_runtime_create(ort_lib_path: ?[*:0]const u8, intra_threads: i64, flags: i64) ?*anyopaque {
    _ = flags;
    const path = if (ort_lib_path) |p| std.mem.span(p) else "";
    const rt = Runtime.init(alloc, path, intra_threads) catch return null;
    return @ptrCast(rt);
}

pub export fn konnx_runtime_destroy(raw: ?*anyopaque) void {
    const rt: *Runtime = @ptrCast(@alignCast(raw orelse return));
    rt.deinit();
}

pub export fn konnx_runtime_available(raw: ?*anyopaque) i64 {
    const rt: *Runtime = @ptrCast(@alignCast(raw orelse return 0));
    return if (rt.isAvailable()) 1 else 0;
}

pub export fn konnx_runtime_provider(raw: ?*anyopaque) [*:0]const u8 {
    const rt: *Runtime = @ptrCast(@alignCast(raw orelse return "unavailable"));
    return @ptrCast(&rt.provider_name[0]);
}

pub export fn konnx_runtime_last_error(raw: ?*anyopaque) [*:0]const u8 {
    const rt: *Runtime = @ptrCast(@alignCast(raw orelse return ""));
    return @ptrCast(&rt.err_buf[0]);
}

pub export fn konnx_session_load(raw_rt: ?*anyopaque, model_path: ?[*:0]const u8) ?*anyopaque {
    const rt: *Runtime = @ptrCast(@alignCast(raw_rt orelse return null));
    const mp = model_path orelse {
        rt.setErr("model_path is NULL");
        return null;
    };
    const sess = Session.load(rt, std.mem.span(mp)) catch return null;
    return @ptrCast(sess);
}

pub export fn konnx_session_destroy(raw_sess: ?*anyopaque) void {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return));
    sess.deinit();
}

pub export fn konnx_session_set_input_shape(raw_sess: ?*anyopaque, name: ?[*:0]const u8, shape_csv: ?[*:0]const u8) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    const n = name orelse return -1;
    const csv = shape_csv orelse return -1;
    sess.setInputShape(std.mem.span(n), std.mem.span(csv)) catch return -2;
    return 0;
}

pub export fn konnx_session_bind_f32(raw_sess: ?*anyopaque, name: ?[*:0]const u8, data: ?[*]const u8, byte_len: usize) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    const n = name orelse return -1;
    const src = data orelse return -1;
    sess.bindBytes(std.mem.span(n), core.runtime.DTYPE_FLOAT, src[0..byte_len]) catch return -2;
    return @intCast(byte_len);
}

pub export fn konnx_session_bind_i64(raw_sess: ?*anyopaque, name: ?[*:0]const u8, data: ?[*]const u8, byte_len: usize) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    const n = name orelse return -1;
    const src = data orelse return -1;
    sess.bindBytes(std.mem.span(n), core.runtime.DTYPE_INT64, src[0..byte_len]) catch return -2;
    return @intCast(byte_len);
}

pub export fn konnx_session_run(raw_sess: ?*anyopaque, output_name: ?[*:0]const u8, out_buf: ?[*]u8, byte_len: usize) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    const out_n = output_name orelse return -1;
    const dst = out_buf orelse return -1;
    const n = sess.run(out_n, dst[0..byte_len]) catch return -2;
    return @intCast(n);
}

pub export fn konnx_session_last_output_len(raw_sess: ?*anyopaque) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return 0));
    sess.mutex.lock();
    defer sess.mutex.unlock();
    return sess.last_out_len;
}

pub export fn konnx_session_last_output_dtype(raw_sess: ?*anyopaque) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return 0));
    sess.mutex.lock();
    defer sess.mutex.unlock();
    return @intCast(sess.last_out_dtype);
}

pub export fn konnx_session_run_multi(raw_sess: ?*anyopaque, output_names_csv: ?[*:0]const u8) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    const csv = output_names_csv orelse return -1;
    const count = sess.runMulti(std.mem.span(csv)) catch return -2;
    return @intCast(count);
}

pub export fn konnx_session_output_len(raw_sess: ?*anyopaque, index: i64, unused: i64) i64 {
    _ = unused;
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    if (index < 0) return -1;
    return sess.outputLen(@intCast(index)) catch return -2;
}

pub export fn konnx_session_output_dtype(raw_sess: ?*anyopaque, index: i64, unused: i64) i64 {
    _ = unused;
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    if (index < 0) return -1;
    const dt = sess.outputDtype(@intCast(index)) catch return -2;
    return @intCast(dt);
}

pub export fn konnx_session_read_output(raw_sess: ?*anyopaque, index: i64, out_buf: ?[*]u8, byte_len: usize) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    if (index < 0) return -1;
    const dst = out_buf orelse return -1;
    const n = sess.readOutput(@intCast(index), dst[0..byte_len]) catch return -2;
    return @intCast(n);
}

pub export fn konnx_sha256_file(reserved: ?*anyopaque, file_path: ?[*:0]const u8, out_hex: ?[*]u8, byte_len: usize) i64 {
    _ = reserved;
    const p = file_path orelse return -1;
    const dst = out_hex orelse return -1;
    if (byte_len < 64) return -1;
    var hex: [64]u8 = undefined;
    core.sha256.hashFileHex(alloc, std.mem.span(p), &hex) catch return -2;
    @memcpy(dst[0..64], &hex);
    return 64;
}
