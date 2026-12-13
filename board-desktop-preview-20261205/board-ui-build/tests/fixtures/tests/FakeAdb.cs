// Isolated deployment-test adapter. This file is compiled only into a test tree.
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;

class FakeAdb
{
    static string Quote(string value)
    {
        return "\"" + value.Replace("\"", "\\\"") + "\"";
    }

    static int Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        string board = Environment.GetEnvironmentVariable("OVEN_TEST_BOARD");
        string bash = Environment.GetEnvironmentVariable("OVEN_TEST_BASH");
        if (String.IsNullOrEmpty(board) || String.IsNullOrEmpty(bash)) return 90;
        string normalized = board.Replace('\\', '/');
        string posix = "/" + Char.ToLowerInvariant(normalized[0]) + normalized.Substring(2);
        string quotedPosix = "'" + posix.Replace("'", "'\\''") + "'";
        if (args.Length == 1 && args[0] == "devices")
        {
            Console.WriteLine("List of devices attached\nTEST_BOARD\tdevice");
            return 0;
        }
        if (args.Length > 0 && args[0] == "-d")
            args = new[] { "-s", "TEST_BOARD" }.Concat(args.Skip(1)).ToArray();
        if (args.Length > 4 && args[2] == "shell")
            args = args.Take(3).Concat(new[] { String.Join(" ", args.Skip(3)) }).ToArray();
        if (args.Length < 4 || args[0] != "-s" || args[1] != "TEST_BOARD") return 91;
        if (args[2] == "push" && args.Length == 5)
        {
            string path = args[4];
            string relative;
            if (path.StartsWith("/userdata/")) relative = path.Substring("/userdata/".Length);
            else if (path.StartsWith("/tmp/")) relative = "_tmp/" + path.Substring("/tmp/".Length);
            else return 92;
            string target = Path.Combine(board, relative.Replace('/', Path.DirectorySeparatorChar));
            Directory.CreateDirectory(Path.GetDirectoryName(target));
            if (String.IsNullOrEmpty(Environment.GetEnvironmentVariable("OVEN_TEST_CLIENT_MODEL"))
                && args[4].EndsWith(".sh"))
                File.WriteAllText(target, File.ReadAllText(args[3]).Replace("/userdata", quotedPosix),
                                  new UTF8Encoding(false));
            else
                File.Copy(args[3], target, true);
            Console.WriteLine("test transfer OK");
            return 0;
        }
        if (args[2] == "shell" && args.Length == 4)
        {
            if (args[3] == "cat /proc/device-tree/model")
            {
                Console.Write("Luckfox Pico Ultra\0");
                return 0;
            }
            string clientModel = Environment.GetEnvironmentVariable("OVEN_TEST_CLIENT_MODEL");
            if (!String.IsNullOrEmpty(clientModel))
            {
                if (args[3].EndsWith("food-classify-lowmem --model"))
                {
                    Console.WriteLine("MODEL SHA256 " + clientModel);
                    return 0;
                }
                if (args[3].Contains("food-classify-lowmem") && args[3].EndsWith(" --scores"))
                {
                    Console.WriteLine("TOP1 " + Environment.GetEnvironmentVariable("OVEN_TEST_CLIENT_TOP1"));
                    Console.WriteLine("LOGITS_HEX " + Environment.GetEnvironmentVariable("OVEN_TEST_CLIENT_SCORES"));
                    return 0;
                }
                if (args[3].StartsWith("rm -f /tmp/oven-shot-"))
                {
                    string name = args[3].Substring("rm -f /tmp/".Length);
                    if (name.Contains("/") || name.Contains("\\")) return 94;
                    File.Delete(Path.Combine(board, "_tmp", name));
                    return 0;
                }
                return 95;
            }
            string command = args[3].Replace("/userdata", quotedPosix);
            var info = new ProcessStartInfo(bash, "--noprofile --norc -c " + Quote(command)) {
                UseShellExecute=false, CreateNoWindow=true
            };
            using (Process p = Process.Start(info)) { p.WaitForExit(); return p.ExitCode; }
        }
        return 93;
    }
}
