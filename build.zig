const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const core_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const shared_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    shared_mod.addImport("kiranaonnx_core", core_mod);

    const shared_lib = b.addLibrary(.{
        .name = "kiranaonnx",
        .linkage = .dynamic,
        .root_module = shared_mod,
    });
    b.installArtifact(shared_lib);

    const static_lib = b.addLibrary(.{
        .name = "kiranaonnx_static",
        .linkage = .static,
        .root_module = shared_mod,
    });
    b.installArtifact(static_lib);

    b.installFile("include/kiranaonnx.h", "include/kiranaonnx.h");

    const test_mod = b.createModule(.{
        .root_source_file = b.path("tests/engine_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    test_mod.addImport("kiranaonnx_core", core_mod);
    test_mod.addImport("kiranaonnx_c_api", shared_mod);
    const unit_tests = b.addTest(.{ .root_module = test_mod });
    const run_tests = b.addRunArtifact(unit_tests);
    b.step("test", "Run kiranaonnx runtime bridge tests").dependOn(&run_tests.step);
}
