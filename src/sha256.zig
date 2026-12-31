//! Streaming constant-memory SHA-256 hashing for ModelHub artifact integrity (`sha256.zig`).

const std = @import("std");
const builtin = @import("builtin");

const hex_chars = "0123456789abcdef";

fn digestToHex(digest: [32]u8, out_hex: *[64]u8) void {
    for (digest, 0..) |b, i| {
        out_hex[i * 2] = hex_chars[b >> 4];
        out_hex[i * 2 + 1] = hex_chars[b & 0x0f];
    }
}

pub fn hashBytesHex(data: []const u8, out_hex: *[64]u8) void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    digestToHex(digest, out_hex);
}

const WinFile = if (builtin.os.tag == .windows) struct {
    const HANDLE = *anyopaque;
    const INVALID_HANDLE: isize = -1;
    const GENERIC_READ: u32 = 0x80000000;
    const FILE_SHARE_READ: u32 = 0x00000001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x00000080;

    extern "kernel32" fn CreateFileW(
        lpFileName: [*:0]const u16,
        dwDesiredAccess: u32,
        dwShareMode: u32,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: u32,
        dwFlagsAndAttributes: u32,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) ?HANDLE;
    extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: u32,
        lpNumberOfBytesRead: *u32,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) c_int;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) c_int;
} else struct {};

/// Streams a local file in 64 KiB chunks and writes its lowercase 64-char SHA-256 hex digest.
pub fn hashFileHex(allocator: std.mem.Allocator, path: []const u8, out_hex: *[64]u8) !void {
    if (path.len == 0) return error.InvalidPath;

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [65536]u8 = undefined;

    if (builtin.os.tag == .windows) {
        const wpath = try std.unicode.utf8ToUtf16LeAllocZ(allocator, path);
        defer allocator.free(wpath);

        const raw = WinFile.CreateFileW(
            wpath.ptr,
            WinFile.GENERIC_READ,
            WinFile.FILE_SHARE_READ,
            null,
            WinFile.OPEN_EXISTING,
            WinFile.FILE_ATTRIBUTE_NORMAL,
            null,
        ) orelse return error.FileOpenFailed;
        if (@as(isize, @bitCast(@intFromPtr(raw))) == WinFile.INVALID_HANDLE) {
            return error.FileOpenFailed;
        }
        defer _ = WinFile.CloseHandle(raw);

        while (true) {
            var n_read: u32 = 0;
            if (WinFile.ReadFile(raw, &buf, @intCast(buf.len), &n_read, null) == 0) {
                return error.FileReadFailed;
            }
            if (n_read == 0) break;
            hasher.update(buf[0..n_read]);
        }
    } else {
        const PosixFile = struct {
            extern "c" fn ferror(stream: *std.c.FILE) c_int;
        };
        const zpath = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(zpath);
        @memcpy(zpath[0..path.len], path);

        const fp = std.c.fopen(zpath.ptr, "rb") orelse return error.FileOpenFailed;
        defer _ = std.c.fclose(fp);

        while (true) {
            const n_read = std.c.fread(&buf, 1, buf.len, fp);
            if (n_read > 0) hasher.update(buf[0..n_read]);
            if (n_read < buf.len) {
                if (PosixFile.ferror(fp) != 0) return error.FileReadFailed;
                break;
            }
        }
    }

    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    digestToHex(digest, out_hex);
}
