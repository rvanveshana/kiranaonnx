const std = @import("std");
const core = @import("kiranaonnx_core");
const c_api = @import("kiranaonnx_c_api");
const rt_mod = core.runtime;

test "runtime gracefully reports status when onnxruntime is absent or present" {
    const rt = try rt_mod.Runtime.init(std.testing.allocator, "", 2);
    defer rt.deinit();
    const prov = std.mem.span(@as([*:0]const u8, @ptrCast(&rt.provider_name[0])));
    try std.testing.expect(prov.len > 0);
}

test "parseShapeCsv validates dims, negative values, non-integers, and max rank" {
    var shape: [rt_mod.MAX_RANK]i64 = undefined;

    const r1 = try rt_mod.parseShapeCsv("1,3,224,224", &shape);
    try std.testing.expectEqual(@as(usize, 4), r1);
    try std.testing.expectEqualSlices(i64, &.{ 1, 3, 224, 224 }, shape[0..r1]);

    const r2 = try rt_mod.parseShapeCsv(" 1 , 77 ", &shape);
    try std.testing.expectEqual(@as(usize, 2), r2);
    try std.testing.expectEqualSlices(i64, &.{ 1, 77 }, shape[0..r2]);

    const r8 = try rt_mod.parseShapeCsv("1,2,3,4,5,6,7,8", &shape);
    try std.testing.expectEqual(@as(usize, 8), r8);

    try std.testing.expectError(error.InvalidShape, rt_mod.parseShapeCsv("", &shape));
    try std.testing.expectError(error.InvalidShape, rt_mod.parseShapeCsv("   ", &shape));
    try std.testing.expectError(error.InvalidShape, rt_mod.parseShapeCsv("1,,224", &shape));
    try std.testing.expectError(error.InvalidShape, rt_mod.parseShapeCsv("1,224,", &shape));
    try std.testing.expectError(error.InvalidShape, rt_mod.parseShapeCsv("1,abc,224", &shape));
    try std.testing.expectError(error.InvalidShape, rt_mod.parseShapeCsv("1,-3,224", &shape));
    try std.testing.expectError(error.InvalidShape, rt_mod.parseShapeCsv("1,2,3,4,5,6,7,8,9", &shape));
}

test "dtypeByteSize and computeTensorByteLen enforce bounds and overflow safety" {
    try std.testing.expectEqual(@as(usize, 4), try rt_mod.dtypeByteSize(rt_mod.DTYPE_FLOAT));
    try std.testing.expectEqual(@as(usize, 4), try rt_mod.dtypeByteSize(rt_mod.DTYPE_INT32));
    try std.testing.expectEqual(@as(usize, 4), try rt_mod.dtypeByteSize(rt_mod.DTYPE_UINT32));
    try std.testing.expectEqual(@as(usize, 2), try rt_mod.dtypeByteSize(rt_mod.DTYPE_FLOAT16));
    try std.testing.expectEqual(@as(usize, 2), try rt_mod.dtypeByteSize(rt_mod.DTYPE_BFLOAT16));
    try std.testing.expectEqual(@as(usize, 2), try rt_mod.dtypeByteSize(rt_mod.DTYPE_INT16));
    try std.testing.expectEqual(@as(usize, 2), try rt_mod.dtypeByteSize(rt_mod.DTYPE_UINT16));
    try std.testing.expectEqual(@as(usize, 1), try rt_mod.dtypeByteSize(rt_mod.DTYPE_INT8));
    try std.testing.expectEqual(@as(usize, 1), try rt_mod.dtypeByteSize(rt_mod.DTYPE_UINT8));
    try std.testing.expectEqual(@as(usize, 1), try rt_mod.dtypeByteSize(rt_mod.DTYPE_BOOL));
    try std.testing.expectEqual(@as(usize, 8), try rt_mod.dtypeByteSize(rt_mod.DTYPE_DOUBLE));
    try std.testing.expectEqual(@as(usize, 8), try rt_mod.dtypeByteSize(rt_mod.DTYPE_INT64));
    try std.testing.expectEqual(@as(usize, 8), try rt_mod.dtypeByteSize(rt_mod.DTYPE_UINT64));

    try std.testing.expectError(error.UnsupportedDtype, rt_mod.dtypeByteSize(0));
    try std.testing.expectError(error.UnsupportedDtype, rt_mod.dtypeByteSize(8)); // STRING
    try std.testing.expectError(error.UnsupportedDtype, rt_mod.dtypeByteSize(99));

    const b1 = try rt_mod.computeTensorByteLen(&.{ 1, 3, 224, 224 }, rt_mod.DTYPE_FLOAT);
    try std.testing.expectEqual(@as(usize, 1 * 3 * 224 * 224 * 4), b1);

    const b2 = try rt_mod.computeTensorByteLen(&.{ 1, 77 }, rt_mod.DTYPE_INT64);
    try std.testing.expectEqual(@as(usize, 77 * 8), b2);

    const b3 = try rt_mod.computeTensorByteLen(&.{ 1, 16 }, rt_mod.DTYPE_FLOAT16);
    try std.testing.expectEqual(@as(usize, 32), b3);

    try std.testing.expectError(error.ShapeOverflow, rt_mod.computeTensorByteLen(&.{ 1_000_000_000, 1_000_000_000, 1_000_000_000 }, rt_mod.DTYPE_DOUBLE));
    try std.testing.expectError(error.InvalidShape, rt_mod.computeTensorByteLen(&.{ 1, -4 }, rt_mod.DTYPE_FLOAT));
}

test "Session.bindBytes reuses matching buffers in place and is OOM-safe" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const alloc = failing.allocator();

    const rt = try rt_mod.Runtime.init(alloc, "__nonexistent_ort_for_unit_test__", 2);
    const sess = try rt_mod.Session.initTestOnly(rt);

    // 1. First bind allocates 16 bytes
    const payload_a: [16]u8 = @splat(1);
    try sess.bindBytes("pixel_values", rt_mod.DTYPE_FLOAT, &payload_a);
    const first_ptr = sess.inputs.items[0].bytes.ptr;

    // 2. Second bind of identical byte length reuses allocation in place (no heap churn!)
    const payload_b: [16]u8 = @splat(2);
    try sess.bindBytes("pixel_values", rt_mod.DTYPE_FLOAT, &payload_b);
    try std.testing.expectEqual(first_ptr, sess.inputs.items[0].bytes.ptr);
    try std.testing.expectEqualSlices(u8, &payload_b, sess.inputs.items[0].bytes);

    // 3. Inject OOM on next reallocation (32 bytes): old buffer MUST remain intact and valid (no double-free!)
    failing.fail_index = failing.alloc_index;
    const payload_big: [32]u8 = @splat(3);
    try std.testing.expectError(error.OutOfMemory, sess.bindBytes("pixel_values", rt_mod.DTYPE_FLOAT, &payload_big));
    try std.testing.expectEqual(first_ptr, sess.inputs.items[0].bytes.ptr);
    try std.testing.expectEqualSlices(u8, &payload_b, sess.inputs.items[0].bytes);

    // 4. Disable fault injection, verify closing Runtime BEFORE Session never UAFs or leaks!
    failing.fail_index = std.math.maxInt(usize);
    try std.testing.expectEqual(@as(usize, 1), rt.activeSessionCount());
    rt.deinit(); // Defers destruction because session still holds a ref
    try std.testing.expectError(error.RuntimeClosed, rt_mod.Session.initTestOnly(rt));
    sess.deinit(); // Releases last ref and destroys Runtime cleanly
}

test "sha256 NIST vectors for bytes and streaming file hashing" {
    var hex: [64]u8 = undefined;
    core.sha256.hashBytesHex("", &hex);
    try std.testing.expectEqualStrings("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", &hex);

    core.sha256.hashBytesHex("abc", &hex);
    try std.testing.expectEqualStrings("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", &hex);

    // Test streaming file hash via C-ABI on build.zig (exists in repo root)
    var file_hex: [64]u8 = undefined;
    const rc = c_api.konnx_sha256_file(null, "build.zig", &file_hex, file_hex.len);
    try std.testing.expectEqual(@as(i64, 64), rc);
    for (file_hex) |ch| {
        try std.testing.expect((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'));
    }

    // Missing file returns -2
    try std.testing.expectEqual(@as(i64, -2), c_api.konnx_sha256_file(null, "__missing_file_xyz__.onnx", &file_hex, file_hex.len));
    // Buffer too small returns -1
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_sha256_file(null, "build.zig", &file_hex, 32));
}

test "C-ABI rejects NULL pointers cleanly without segfaults" {
    try std.testing.expectEqualStrings(core.version, std.mem.span(c_api.konnx_version()));

    c_api.konnx_runtime_destroy(null);
    try std.testing.expectEqual(@as(i64, 0), c_api.konnx_runtime_available(null));
    try std.testing.expectEqualStrings("unavailable", std.mem.span(c_api.konnx_runtime_provider(null)));
    try std.testing.expectEqualStrings("", std.mem.span(c_api.konnx_runtime_last_error(null)));

    try std.testing.expect(c_api.konnx_session_load(null, null) == null);
    try std.testing.expect(c_api.konnx_session_load(null, "model.onnx") == null);
    c_api.konnx_session_destroy(null);

    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_session_set_input_shape(null, null, null));
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_session_bind_f32(null, null, null, 0));
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_session_bind_i64(null, null, null, 0));
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_session_run(null, null, null, 0));
    try std.testing.expectEqual(@as(i64, 0), c_api.konnx_session_last_output_len(null));
    try std.testing.expectEqual(@as(i64, 0), c_api.konnx_session_last_output_dtype(null));
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_session_run_multi(null, null));
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_session_output_len(null, 0, 0));
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_session_output_dtype(null, 0, 0));
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_session_read_output(null, 0, null, 0));
    try std.testing.expectEqual(@as(i64, -1), c_api.konnx_sha256_file(null, null, null, 0));

    // Create a runtime with NULL ort_lib_path (should default cleanly to "" and destroy cleanly)
    const raw_rt = c_api.konnx_runtime_create(null, 2, 0);
    try std.testing.expect(raw_rt != null);
    try std.testing.expect(c_api.konnx_session_load(raw_rt, null) == null);
    c_api.konnx_runtime_destroy(raw_rt);
}
