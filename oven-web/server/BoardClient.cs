using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

internal sealed class BoardInfo
{
    internal string Serial, Version, Checkpoint, Identity;
}
internal sealed class Candidate
{
    public string label { get; set; }
    public double probability { get; set; }
}
internal sealed class BoardResult
{
    public string serial { get; set; }
    public string version { get; set; }
    public string checkpoint { get; set; }
    public double milliseconds { get; set; }
    public Candidate[] candidates { get; set; }
}
internal static class BoardClient
{
    internal static readonly string[] Labels = { "南瓜", "吐司", "牛排", "玉米", "西兰花", "鸡翅", "芦笋", "培根", "三文鱼", "整鸡", "土豆", "香肠", "薯条", "可颂" };
    private const string BaseHash = "624d7d3bd14cc79bdbddbf93d3566c7927da6ff76670f072ea944c9d1cbf0133";
    private const string PreviousHash = "0258a5977b4d88f33e86d6014e0dc60a36d512b63e3ab7f9a64ce7c2f15884c4";
    private const string Runner = "/userdata/oven-food/food-classify-lowmem";
    private static readonly object Gate = new object();

    private static string FindAdb()
    {
        var root = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
        for (int i = 0; root != null && i < 5; ++i, root = root.Parent)
        {
            string path = Path.Combine(root.FullName, "tools", "adb", "adb.exe");
            if (File.Exists(path)) return path;
        }
        return Path.Combine(AppRuntime.Prepare(), "tools", "adb", "adb.exe");
    }
    private static string Quote(string text)
    {
        if (text.Contains("\"") || text.Contains("\n") || text.Contains("\r")) throw new ArgumentException("Invalid ADB argument.");
        return "\"" + text + "\"";
    }
    private static string Run(string tool, params string[] args)
    {
        var info = new ProcessStartInfo(tool, String.Join(" ", args.Select(Quote))) {
            UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true,
            RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        using (var p = Process.Start(info))
        {
            var stdout = p.StandardOutput.ReadToEndAsync();
            var stderr = p.StandardError.ReadToEndAsync();
            if (!p.WaitForExit(30000)) { p.Kill(); throw new IOException("开发板响应超时，请重新接好 USB&POWER。" ); }
            string output = stdout.Result, error = stderr.Result;
            if (p.ExitCode != 0) throw new IOException("开发板通信失败，请检查 USB&POWER 连接。\n" + error + output);
            return output;
        }
    }
    private static BoardInfo ProbeCore(string adb)
    {
        string devices = Run(adb, "devices");
        string[] serials = Regex.Matches(devices, @"(?m)^([^\s]+)\s+device\s*\r?$")
            .Cast<Match>().Select(m => m.Groups[1].Value).ToArray();
        if (serials.Length == 0) throw new IOException("未检测到开发板。请用数据线连接 USB&POWER，等启动后点击「检查连接」。");
        if (serials.Length != 1) throw new IOException("检测到多个 ADB 设备。请暂时断开手机或其他开发板后重试。");
        string serial = serials[0];
        string board = Run(adb, "-s", serial, "shell", "cat /proc/device-tree/model");
        if (!board.Contains("Luckfox Pico Ultra")) throw new IOException("当前设备不是 Luckfox Pico Ultra，请检查连接。");
        string model = Run(adb, "-s", serial, "shell", Runner + " --model").Trim();
        if (model.Contains("SHA256 " + BaseHash)) return new BoardInfo { Serial=serial, Version="S30 基础版", Checkpoint=BaseHash, Identity=model };
        if (model.Contains("SHA256 " + PreviousHash)) return new BoardInfo { Serial=serial, Version="S30 定向补强 280", Checkpoint=PreviousHash, Identity=model };
        throw new IOException("板内模型不是已适配的两版 S30 模型。请使用配套部署工具安装；本软件不会覆盖板内文件。");
    }
    internal static BoardInfo Probe()
    {
        lock (Gate) return ProbeCore(FindAdb());
    }
    internal static BoardResult Classify(byte[] pixels)
    {
        if (pixels.Length != 224*224*3) throw new ArgumentException("图片必须为 224×224 RGB。");
        lock (Gate)
        {
            var watch = Stopwatch.StartNew();
            string adb = FindAdb();
            BoardInfo board = ProbeCore(adb);
            string local = Path.GetTempFileName();
            string remote = "/tmp/oven-shot-" + Guid.NewGuid().ToString("N") + ".rgb";
            try
            {
                File.WriteAllBytes(local, pixels);
                Run(adb, "-s", board.Serial, "push", local, remote);
                string output = Run(adb, "-s", board.Serial, "shell", Runner + " /userdata/oven-food/weights.f32 " + remote + " --scores");
                Candidate[] candidates = Scores(output);
                // Recheck identity before accepting results if a deployment occurred concurrently.
                string after = Run(adb, "-s", board.Serial, "shell", Runner + " --model");
                if (!after.Contains("SHA256 " + board.Checkpoint)) throw new IOException("识别期间模型版本发生变化，请重新识别。");
                return new BoardResult { serial=board.Serial, version=board.Version, checkpoint=board.Checkpoint,
                    milliseconds=watch.Elapsed.TotalMilliseconds, candidates=candidates };
            }
            finally
            {
                try { Run(adb, "-s", board.Serial, "shell", "rm -f " + remote); } catch { }
                File.Delete(local);
            }
        }
    }
    private static Candidate[] Scores(string output)
    {
        var top = Regex.Match(output, @"^TOP1[ \t]+([^\r\n]+)", RegexOptions.Multiline);
        var match = Regex.Match(output, @"^LOGITS_HEX[ \t]+([^\r\n]+)", RegexOptions.Multiline);
        if (!top.Success || !match.Success) throw new IOException("开发板没有返回完整识别结果。");
        string[] fields = match.Groups[1].Value.Split(new[] {' ', '\t'}, StringSplitOptions.RemoveEmptyEntries);
        if (fields.Length != Labels.Length) throw new IOException("开发板返回的类别数量不匹配。");
        var scores = new double[fields.Length];
        for (int i=0; i<fields.Length; ++i)
        {
            uint bits;
            if (fields[i].Length != 8 || !UInt32.TryParse(fields[i], NumberStyles.HexNumber, CultureInfo.InvariantCulture, out bits))
                throw new IOException("开发板返回无效分数。");
            float value = BitConverter.ToSingle(BitConverter.GetBytes(bits),0);
            if (Single.IsNaN(value) || Single.IsInfinity(value)) throw new IOException("开发板返回非有限分数。");
            scores[i] = value;
        }
        int[] order = Enumerable.Range(0,scores.Length).OrderByDescending(i=>scores[i]).ToArray();
        if (Labels[order[0]] != top.Groups[1].Value.Trim()) throw new IOException("模型类别顺序不匹配。");
        double[] exp = scores.Select(s=>Math.Exp(s-scores.Max())).ToArray();
        double sum = exp.Sum();
        return order.Select(i=>new Candidate {label=Labels[i],probability=exp[i]/sum}).ToArray();
    }
}
