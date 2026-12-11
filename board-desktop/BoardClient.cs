using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

internal static class BoardClient
{
	private const string BaseHash = "624d7d3bd14cc79bdbddbf93d3566c7927da6ff76670f072ea944c9d1cbf0133";

	private const string PreviousHash = "0258a5977b4d88f33e86d6014e0dc60a36d512b63e3ab7f9a64ce7c2f15884c4";

	private const string Runner = "/userdata/oven-food/food-classify-lowmem";

	internal static readonly string[] Labels = new string[14]
	{
		"南瓜", "吐司", "牛排", "玉米", "西兰花", "鸡翅", "芦笋", "培根", "三文鱼", "整鸡",
		"土豆", "香肠", "薯条", "可颂"
	};

	private static readonly object Gate = new object();

	private static string FindAdb()
	{
		DirectoryInfo directoryInfo = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
		int num = 0;
		while (directoryInfo != null && num < 5)
		{
			string text = Path.Combine(directoryInfo.FullName, "tools", "adb", "adb.exe");
			if (File.Exists(text))
			{
				return text;
			}
			num++;
			directoryInfo = directoryInfo.Parent;
		}
		return Path.Combine(AppRuntime.Prepare(), "tools", "adb", "adb.exe");
	}

	private static string Quote(string text)
	{
		if (text.Contains("\"") || text.Contains("\n") || text.Contains("\r"))
		{
			throw new ArgumentException("Invalid ADB argument.");
		}
		return "\"" + text + "\"";
	}

	private static string Run(string tool, params string[] args)
	{
		ProcessStartInfo processStartInfo = new ProcessStartInfo(tool, string.Join(" ", args.Select(Quote)));
		processStartInfo.UseShellExecute = false;
		processStartInfo.CreateNoWindow = true;
		processStartInfo.RedirectStandardOutput = true;
		processStartInfo.RedirectStandardError = true;
		processStartInfo.StandardOutputEncoding = Encoding.UTF8;
		processStartInfo.StandardErrorEncoding = Encoding.UTF8;
		ProcessStartInfo startInfo = processStartInfo;
		using (Process process = Process.Start(startInfo))
		{
			Task<string> task = process.StandardOutput.ReadToEndAsync();
			Task<string> task2 = process.StandardError.ReadToEndAsync();
			if (!process.WaitForExit(30000))
			{
				process.Kill();
				throw new IOException("开发板响应超时，请重新接好 USB&POWER。");
			}
			string result = task.Result;
			string result2 = task2.Result;
			if (process.ExitCode != 0)
			{
				throw new IOException("开发板通信失败，请检查 USB&POWER 连接。\n" + result2 + result);
			}
			return result;
		}
	}

	private static BoardInfo ProbeCore(string adb)
	{
		string input = Run(adb, "devices");
		string[] array = (from Match m in Regex.Matches(input, "(?m)^([^\\s]+)\\s+device\\s*\\r?$")
			select m.Groups[1].Value).ToArray();
		if (array.Length == 0)
		{
			throw new IOException("未检测到开发板。请用数据线连接 USB&POWER，等启动后点击「检查连接」。");
		}
		if (array.Length != 1)
		{
			throw new IOException("检测到多个 ADB 设备。请暂时断开手机或其他开发板后重试。");
		}
		string text = array[0];
		string text2 = Run(adb, "-s", text, "shell", "cat /proc/device-tree/model");
		if (!text2.Contains("Luckfox Pico Ultra"))
		{
			throw new IOException("当前设备不是 Luckfox Pico Ultra，请检查连接。");
		}
		string text3 = Run(adb, "-s", text, "shell", "/userdata/oven-food/food-classify-lowmem --model").Trim();
		if (text3.Contains("SHA256 624d7d3bd14cc79bdbddbf93d3566c7927da6ff76670f072ea944c9d1cbf0133"))
		{
			BoardInfo boardInfo = new BoardInfo();
			boardInfo.Serial = text;
			boardInfo.Version = "S30 基础版";
			boardInfo.Checkpoint = "624d7d3bd14cc79bdbddbf93d3566c7927da6ff76670f072ea944c9d1cbf0133";
			boardInfo.Identity = text3;
			return boardInfo;
		}
		if (text3.Contains("SHA256 0258a5977b4d88f33e86d6014e0dc60a36d512b63e3ab7f9a64ce7c2f15884c4"))
		{
			BoardInfo boardInfo2 = new BoardInfo();
			boardInfo2.Serial = text;
			boardInfo2.Version = "S30 定向补强 280";
			boardInfo2.Checkpoint = "0258a5977b4d88f33e86d6014e0dc60a36d512b63e3ab7f9a64ce7c2f15884c4";
			boardInfo2.Identity = text3;
			return boardInfo2;
		}
		throw new IOException("板内模型不是已适配的两版 S30 模型。请使用配套部署工具安装；本软件不会覆盖板内文件。");
	}

	internal static BoardInfo Probe()
	{
		lock (Gate)
		{
			return ProbeCore(FindAdb());
		}
	}

	internal static BoardResult Classify(byte[] pixels)
	{
		if (pixels.Length != 150528)
		{
			throw new ArgumentException("图片必须为 224×224 RGB。");
		}
		lock (Gate)
		{
			Stopwatch stopwatch = Stopwatch.StartNew();
			string text = FindAdb();
			BoardInfo boardInfo = ProbeCore(text);
			string tempFileName = Path.GetTempFileName();
			string text2 = "/tmp/oven-shot-" + Guid.NewGuid().ToString("N") + ".rgb";
			try
			{
				File.WriteAllBytes(tempFileName, pixels);
				Run(text, "-s", boardInfo.Serial, "push", tempFileName, text2);
				var boardCommand = Stopwatch.StartNew();
				string output = Run(text, "-s", boardInfo.Serial, "shell", "/userdata/oven-food/food-classify-lowmem /userdata/oven-food/weights.f32 " + text2 + " --scores");
				boardCommand.Stop();
				Candidate[] candidates = Scores(output);
				string text3 = Run(text, "-s", boardInfo.Serial, "shell", "/userdata/oven-food/food-classify-lowmem --model");
				if (!text3.Contains("SHA256 " + boardInfo.Checkpoint))
				{
					throw new IOException("识别期间模型版本发生变化，请重新识别。");
				}
				BoardResult boardResult = new BoardResult();
				boardResult.serial = boardInfo.Serial;
				boardResult.version = boardInfo.Version;
				boardResult.checkpoint = boardInfo.Checkpoint;
				boardResult.milliseconds = stopwatch.Elapsed.TotalMilliseconds;
				boardResult.boardCommandMilliseconds = boardCommand.Elapsed.TotalMilliseconds;
				boardResult.candidates = candidates;
				return boardResult;
			}
			finally
			{
				try
				{
					Run(text, "-s", boardInfo.Serial, "shell", "rm -f " + text2);
				}
				catch
				{
				}
				File.Delete(tempFileName);
			}
		}
	}

	private static Candidate[] Scores(string output)
	{
		Match match = Regex.Match(output, "^TOP1[ \\t]+([^\\r\\n]+)", RegexOptions.Multiline);
		Match match2 = Regex.Match(output, "^LOGITS_HEX[ \\t]+([^\\r\\n]+)", RegexOptions.Multiline);
		if (!match.Success || !match2.Success)
		{
			throw new IOException("开发板没有返回完整识别结果。");
		}
		string[] array = match2.Groups[1].Value.Split(new char[2] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
		if (array.Length != Labels.Length)
		{
			throw new IOException("开发板返回的类别数量不匹配。");
		}
		double[] scores = new double[array.Length];
		for (int i = 0; i < array.Length; i++)
		{
			uint result;
			if (array[i].Length != 8 || !uint.TryParse(array[i], NumberStyles.HexNumber, CultureInfo.InvariantCulture, out result))
			{
				throw new IOException("开发板返回无效分数。");
			}
			float num = BitConverter.ToSingle(BitConverter.GetBytes(result), 0);
			if (float.IsNaN(num) || float.IsInfinity(num))
			{
				throw new IOException("开发板返回非有限分数。");
			}
			scores[i] = num;
		}
		int[] array2 = (from num2 in Enumerable.Range(0, scores.Length)
			orderby scores[num2] descending
			select num2).ToArray();
		if (Labels[array2[0]] != match.Groups[1].Value.Trim())
		{
			throw new IOException("模型类别顺序不匹配。");
		}
		double[] exp = scores.Select((double s) => Math.Exp(s - scores.Max())).ToArray();
		double sum = exp.Sum();
		return array2.Select((int num2) => new Candidate
		{
			label = Labels[num2],
			probability = exp[num2] / sum
		}).ToArray();
	}
}
