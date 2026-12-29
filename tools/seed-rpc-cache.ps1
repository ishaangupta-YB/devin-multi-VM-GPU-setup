<#
Pre-fills the llama.cpp rpc-server tensor cache from local GGUF file(s), so the head node
only sends tensor hashes (not weights) over the network.

Cache layout (ggml-rpc.cpp, build b13368): <LLAMA_CACHE or %LOCALAPPDATA%\llama.cpp>\rpc\<hash>
where <hash> is the 16-hex-digit FNV-1a 64 of the whole tensor's bytes; only tensors larger
than 10 MiB are looked up by hash.

Sources are local GGUF paths or https URLs. A URL is read with HTTP range requests, so only
the selected tensors are downloaded and the GGUF itself is never written to disk.
-BlockFrom/-BlockTo keep only tensors of transformer blocks in that range (blk.N.*);
-IncludeNonBlock also keeps tensors outside blocks (output.weight, token_embd.weight).

Usage: seed-rpc-cache.ps1 -Gguf <path-or-url>[,...] [-BlockFrom 0 -BlockTo 11] [-IncludeNonBlock]
                          [-CacheDir dir] [-ListOnly] [-Threads 8]
#>
param(
    [Parameter(Mandatory = $true)][string[]]$Gguf,
    [string]$CacheDir,
    [switch]$ListOnly,
    [int]$Threads = 8,
    [int]$BlockFrom = -1,
    [int]$BlockTo = -1,
    [switch]$IncludeNonBlock
)
$ErrorActionPreference = 'Stop'
if (-not $CacheDir) {
    $base = if ($env:LLAMA_CACHE) { $env:LLAMA_CACHE } else { Join-Path $env:LOCALAPPDATA 'llama.cpp' }
    $CacheDir = Join-Path $base 'rpc'
}

Add-Type -Language CSharp -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Text.RegularExpressions;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

public class GgufTensor {
    public string Name; public uint Type; public ulong NBytes; public long FileOffset;
    public string Hash; public string Status;
}

public static class RpcCacheSeeder {
    public const long HashThreshold = 10L * 1024 * 1024;

    static readonly Dictionary<uint, int[]> Types = new Dictionary<uint, int[]> {
        {0, new[]{1,4}}, {1, new[]{1,2}}, {2, new[]{32,18}}, {3, new[]{32,20}},
        {6, new[]{32,22}}, {7, new[]{32,24}}, {8, new[]{32,34}}, {9, new[]{32,36}},
        {10, new[]{256,84}}, {11, new[]{256,110}}, {12, new[]{256,144}}, {13, new[]{256,176}},
        {14, new[]{256,210}}, {15, new[]{256,292}},
        {24, new[]{1,1}}, {25, new[]{1,2}}, {26, new[]{1,4}}, {27, new[]{1,8}}, {28, new[]{1,8}},
        {30, new[]{1,2}}
    };

    static string ReadStr(BinaryReader r) {
        ulong n = r.ReadUInt64();
        if (n > (1UL << 30)) throw new InvalidDataException("string too long");
        return Encoding.UTF8.GetString(r.ReadBytes((int)n));
    }

    static readonly int[] Fixed = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

    // returns the value for uint32 scalars (needed for general.alignment), else null
    static object SkipValue(BinaryReader r, uint t) {
        if (t == 8) { ReadStr(r); return null; }
        if (t == 9) {
            uint et = r.ReadUInt32(); ulong n = r.ReadUInt64();
            if (et == 8 || et == 9) { for (ulong i = 0; i < n; i++) SkipValue(r, et); }
            else {
                if (et >= Fixed.Length || Fixed[et] == 0) throw new InvalidDataException("bad array type " + et);
                r.BaseStream.Seek((long)n * Fixed[et], SeekOrigin.Current);
            }
            return null;
        }
        if (t >= Fixed.Length || Fixed[t] == 0) throw new InvalidDataException("bad value type " + t);
        if (t == 4) return r.ReadUInt32();
        r.BaseStream.Seek(Fixed[t], SeekOrigin.Current);
        return null;
    }

    public static bool IsUrl(string s) { return s.StartsWith("https://") || s.StartsWith("http://"); }

    sealed class ResponseStream : Stream {
        readonly HttpWebResponse _resp;
        readonly Stream _inner;
        public ResponseStream(HttpWebResponse resp) { _resp = resp; _inner = resp.GetResponseStream(); }
        public override bool CanRead { get { return _inner.CanRead; } }
        public override bool CanSeek { get { return false; } }
        public override bool CanWrite { get { return false; } }
        public override long Length { get { throw new NotSupportedException(); } }
        public override long Position { get { throw new NotSupportedException(); } set { throw new NotSupportedException(); } }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) { return _inner.Read(buffer, offset, count); }
        public override long Seek(long offset, SeekOrigin origin) { throw new NotSupportedException(); }
        public override void SetLength(long value) { throw new NotSupportedException(); }
        public override void Write(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }
        protected override void Dispose(bool disposing) {
            if (disposing) { _inner.Dispose(); _resp.Close(); }
            base.Dispose(disposing);
        }
    }

    static Stream OpenRange(string src, long from, long count, out long total) {
        if (!IsUrl(src)) {
            var f = new FileStream(src, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
            total = f.Length; f.Seek(from, SeekOrigin.Begin); return f;
        }
        Exception last = null;
        for (int attempt = 0; attempt < 6; attempt++) {
            try {
                var req = (HttpWebRequest)WebRequest.Create(src);
                req.AddRange(from, from + count - 1);
                req.Timeout = 60000; req.ReadWriteTimeout = 120000; req.UserAgent = "t4-cluster-seeder";
                var resp = (HttpWebResponse)req.GetResponse();
                if (resp.StatusCode != HttpStatusCode.PartialContent) { resp.Close(); throw new IOException("server ignored the range request: " + (int)resp.StatusCode); }
                string cr = resp.Headers["Content-Range"];
                if (string.IsNullOrEmpty(cr) || cr.IndexOf('/') < 0) { resp.Close(); throw new IOException("missing Content-Range header"); }
                total = long.Parse(cr.Substring(cr.IndexOf('/') + 1));
                return new ResponseStream(resp);
            } catch (Exception e) { last = e; Thread.Sleep(2000 * (attempt + 1)); }
        }
        throw new IOException("range request failed: " + src, last);
    }

    static void ReadFull(Stream st, byte[] buf, int want, string what) {
        int got = 0;
        while (got < want) {
            int n = st.Read(buf, got, want - got);
            if (n <= 0) throw new EndOfStreamException(what);
            got += n;
        }
    }

    public static List<GgufTensor> Parse(string src) {
        if (!IsUrl(src)) {
            using (var fs = new FileStream(src, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20))
                return Parse(fs, fs.Length, src);
        }
        for (int mb = 16; ; mb *= 4) {
            long total;
            byte[] head;
            using (var st = OpenRange(src, 0, 1, out total)) { }
            int n = (int)Math.Min((long)mb << 20, total);
            head = new byte[n];
            using (var st = OpenRange(src, 0, n, out total)) ReadFull(st, head, n, "header");
            try { return Parse(new MemoryStream(head), total, src); }
            catch (EndOfStreamException) { if (n >= total || mb >= 1024) throw; }
        }
    }

    static List<GgufTensor> Parse(Stream fs, long fileLength, string path) {
        var list = new List<GgufTensor>();
        using (var r = new BinaryReader(fs)) {
            if (r.ReadUInt32() != 0x46554747) throw new InvalidDataException("not a GGUF file: " + path);
            uint ver = r.ReadUInt32();
            if (ver < 2 || ver > 3) throw new InvalidDataException("unsupported GGUF version " + ver);
            ulong nT = r.ReadUInt64(), nKv = r.ReadUInt64();
            ulong align = 32;
            for (ulong i = 0; i < nKv; i++) {
                string k = ReadStr(r); uint t = r.ReadUInt32();
                object v = SkipValue(r, t);
                if (k == "general.alignment" && v != null) align = (uint)v;
            }
            var rel = new List<ulong>();
            for (ulong i = 0; i < nT; i++) {
                var t = new GgufTensor();
                t.Name = ReadStr(r);
                uint nd = r.ReadUInt32();
                ulong ne = 1;
                for (uint d = 0; d < nd; d++) ne = checked(ne * r.ReadUInt64());
                t.Type = r.ReadUInt32();
                rel.Add(r.ReadUInt64());
                int[] ts;
                if (!Types.TryGetValue(t.Type, out ts)) throw new InvalidDataException("unknown ggml type " + t.Type + " for " + t.Name);
                if (ne % (ulong)ts[0] != 0) throw new InvalidDataException("element count not a multiple of block size: " + t.Name);
                t.NBytes = ne / (ulong)ts[0] * (ulong)ts[1];
                list.Add(t);
            }
            ulong pos = (ulong)fs.Position;
            ulong dataStart = (pos + align - 1) / align * align;
            for (int i = 0; i < list.Count; i++) {
                list[i].FileOffset = (long)(dataStart + rel[i]);
                if ((ulong)list[i].FileOffset + list[i].NBytes > (ulong)fileLength)
                    throw new InvalidDataException("tensor past end of file (truncated download?): " + list[i].Name);
            }
            // layout check: each tensor must end at or before the next one starts, within one alignment unit
            var idx = new List<int>(); for (int i = 0; i < list.Count; i++) idx.Add(i);
            idx.Sort((a, b) => rel[a].CompareTo(rel[b]));
            for (int j = 0; j + 1 < idx.Count; j++) {
                ulong end = rel[idx[j]] + list[idx[j]].NBytes, next = rel[idx[j + 1]];
                if (end > next || next - end >= align)
                    throw new InvalidDataException("tensor size table disagrees with file layout at " + list[idx[j]].Name);
            }
        }
        return list;
    }

    static void One(string src, GgufTensor t, string cacheDir, bool listOnly) {
        Exception last = null;
        for (int attempt = 0; attempt < 4; attempt++) {
            try { OneTry(src, t, cacheDir, listOnly); return; }
            catch (Exception e) { last = e; if (!IsUrl(src)) break; Thread.Sleep(3000); }
        }
        throw new IOException("failed on tensor " + t.Name, last);
    }

    static void OneTry(string src, GgufTensor t, string cacheDir, bool listOnly) {
        byte[] buf = new byte[(int)Math.Min((ulong)(8 << 20), t.NBytes)];
        ulong h = 0xcbf29ce484222325UL;
        string tmp = listOnly ? null : Path.Combine(cacheDir, "tmp-" + Guid.NewGuid().ToString("N"));
        FileStream o = listOnly ? null : new FileStream(tmp, FileMode.CreateNew, FileAccess.Write, FileShare.None, 1 << 20);
        try {
            long total;
            using (var st = OpenRange(src, t.FileOffset, (long)t.NBytes, out total)) {
                ulong left = t.NBytes;
                while (left > 0) {
                    int want = (int)Math.Min((ulong)buf.Length, left);
                    ReadFull(st, buf, want, t.Name);
                    unchecked { for (int i = 0; i < want; i++) { h ^= buf[i]; h *= 0x100000001b3UL; } }
                    if (o != null) o.Write(buf, 0, want);
                    left -= (ulong)want;
                }
            }
        } catch { if (o != null) { o.Dispose(); File.Delete(tmp); } throw; }
        t.Hash = h.ToString("x16");
        if (o == null) { t.Status = "listed"; return; }
        o.Dispose();
        string dst = Path.Combine(cacheDir, t.Hash);
        if (File.Exists(dst) && (ulong)new FileInfo(dst).Length == t.NBytes) { File.Delete(tmp); t.Status = "exists"; }
        else { if (File.Exists(dst)) File.Delete(dst); File.Move(tmp, dst); t.Status = "written"; }
    }

    public static List<GgufTensor> Run(string src, string cacheDir, bool listOnly, int threads, int blockFrom, int blockTo, bool nonBlock) {
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        ServicePointManager.DefaultConnectionLimit = 64;
        var all = Parse(src);
        var rx = new Regex(@"^blk\.(\d+)\.");
        var big = all.FindAll(t => {
            if ((long)t.NBytes <= HashThreshold) return false;
            if (blockFrom < 0 && blockTo < 0) return true;
            var m = rx.Match(t.Name);
            if (!m.Success) return nonBlock;
            int b = int.Parse(m.Groups[1].Value);
            return b >= blockFrom && b <= blockTo;
        });
        if (!listOnly) Directory.CreateDirectory(cacheDir);
        Parallel.ForEach(big, new ParallelOptions { MaxDegreeOfParallelism = threads }, t => One(src, t, cacheDir, listOnly));
        return big;
    }
}
'@

$sw = [Diagnostics.Stopwatch]::StartNew()
$total = 0; $bytes = [uint64]0
foreach ($g in $Gguf) {
    $path = if ($g -match '^https?://') { $g } else { (Resolve-Path $g).Path }
    $res = [RpcCacheSeeder]::Run($path, $CacheDir, [bool]$ListOnly, $Threads, $BlockFrom, $BlockTo, [bool]$IncludeNonBlock)
    foreach ($t in $res) {
        "{0} {1} {2} {3}" -f $t.Hash, $t.NBytes, $t.Status, $t.Name
        $bytes += $t.NBytes
    }
    $total += $res.Count
}
"SEEDED tensors=$total bytes=$bytes cache=$CacheDir seconds=$([int]$sw.Elapsed.TotalSeconds)"
