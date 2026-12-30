const std = @import("std");
const core = @import("kiranaonnx_core");

test "runtime gracefully reports status when onnxruntime is absent or present" {
    const rt = try core.runtime.Runtime.init(std.testing.allocator, "", 2);
    defer rt.deinit();
    const prov = std.mem.span(@as([*:0]const u8, @ptrCast(&rt.provider_name[0])));
    try std.testing.expect(prov.len > 0);
}
