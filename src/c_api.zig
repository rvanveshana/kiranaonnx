//! Exported C-ABI (`c_api.zig`) for KiranaONNX.

const std = @import("std");
const core = @import("kiranaonnx_core");
const Runtime = core.runtime.Runtime;
const Session = core.runtime.Session;

const alloc = std.heap.c_allocator;

export fn konnx_version() [*:0]const u8 {
    return core.version;
}

export fn konnx_runtime_create(ort_lib_path: [*:0]const u8, intra_threads: i64, flags: i64) ?*anyopaque {
    _ = flags;
    const rt = Runtime.init(alloc, std.mem.span(ort_lib_path), intra_threads) catch return null;
    return @ptrCast(rt);
}

export fn konnx_runtime_destroy(raw: ?*anyopaque) void {
    const rt: *Runtime = @ptrCast(@alignCast(raw orelse return));
    rt.deinit();
}

export fn konnx_runtime_available(raw: ?*anyopaque) i64 {
    const rt: *Runtime = @ptrCast(@alignCast(raw orelse return 0));
    return if (rt.isAvailable()) 1 else 0;
}

export fn konnx_runtime_provider(raw: ?*anyopaque) [*:0]const u8 {
    const rt: *Runtime = @ptrCast(@alignCast(raw orelse return "unavailable"));
    return @ptrCast(&rt.provider_name[0]);
}

export fn konnx_runtime_last_error(raw: ?*anyopaque) [*:0]const u8 {
    const rt: *Runtime = @ptrCast(@alignCast(raw orelse return ""));
    return @ptrCast(&rt.err_buf[0]);
}

export fn konnx_session_load(raw_rt: ?*anyopaque, model_path: [*:0]const u8) ?*anyopaque {
    const rt: *Runtime = @ptrCast(@alignCast(raw_rt orelse return null));
    const sess = Session.load(rt, std.mem.span(model_path)) catch return null;
    return @ptrCast(sess);
}

export fn konnx_session_destroy(raw_sess: ?*anyopaque) void {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return));
    sess.deinit();
}

export fn konnx_session_set_input_shape(raw_sess: ?*anyopaque, name: [*:0]const u8, shape_csv: [*:0]const u8) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    sess.setInputShape(std.mem.span(name), std.mem.span(shape_csv)) catch return -2;
    return 0;
}

export fn konnx_session_bind_f32(raw_sess: ?*anyopaque, name: [*:0]const u8, data: ?[*]const u8, byte_len: usize) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    const src = data orelse return -1;
    sess.bindBytes(std.mem.span(name), 1, src[0..byte_len]) catch return -2;
    return @intCast(byte_len);
}

export fn konnx_session_bind_i64(raw_sess: ?*anyopaque, name: [*:0]const u8, data: ?[*]const u8, byte_len: usize) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    const src = data orelse return -1;
    sess.bindBytes(std.mem.span(name), 7, src[0..byte_len]) catch return -2;
    return @intCast(byte_len);
}

export fn konnx_session_run(raw_sess: ?*anyopaque, output_name: [*:0]const u8, out_buf: ?[*]u8, byte_len: usize) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return -1));
    const dst = out_buf orelse return -1;
    const n = sess.run(output_name, dst[0..byte_len]) catch return -2;
    return @intCast(n);
}

export fn konnx_session_last_output_len(raw_sess: ?*anyopaque) i64 {
    const sess: *Session = @ptrCast(@alignCast(raw_sess orelse return 0));
    return sess.last_out_len;
}
