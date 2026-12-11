using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;

internal static class BoardImage
{
internal static Bitmap ReadImage(string path)
	{
		string text = Path.GetExtension(path).ToLowerInvariant();
		if (!new string[4] { ".jpg", ".jpeg", ".png", ".webp" }.Contains(text))
		{
			throw new IOException("请选择 JPG、PNG 或 WebP 图片。");
		}
		long length = new FileInfo(path).Length;
		if (length <= 0 || length > 10485760)
		{
			throw new IOException("图片不能为空，且不得超过 10 MB。");
		}
		if (text == ".webp")
		{
			string text2 = Path.Combine(Path.GetTempPath(), "oven-decode-" + Guid.NewGuid().ToString("N") + ".png");
			try
			{
				string text3 = AppRuntime.Prepare();
				ProcessStartInfo processStartInfo = new ProcessStartInfo(Path.Combine(text3, "python.exe"), "decode_image.py \"" + path + "\" \"" + text2 + "\"");
				processStartInfo.WorkingDirectory = text3;
				processStartInfo.UseShellExecute = false;
				processStartInfo.CreateNoWindow = true;
				ProcessStartInfo startInfo = processStartInfo;
				using (Process process = Process.Start(startInfo))
				{
					if (!process.WaitForExit(20000))
					{
						process.Kill();
						throw new IOException("图片解码超时。");
					}
					if (process.ExitCode != 0)
					{
						throw new IOException("无法读取这张图片。");
					}
				}
				using (Image original = Image.FromFile(text2))
				{
					return new Bitmap(original);
				}
			}
			finally
			{
				if (File.Exists(text2))
				{
					File.Delete(text2);
				}
			}
		}
		using (Image image = Image.FromFile(path))
		{
			if (image.Width > 16000 || image.Height > 16000 || (long)image.Width * (long)image.Height > 60000000)
			{
				throw new IOException("图片分辨率过大，请先缩小图片。");
			}
			try
			{
				if (image.PropertyIdList.Contains(274))
				{
					int num = BitConverter.ToUInt16(image.GetPropertyItem(274).Value, 0);
					RotateFlipType[] array = new RotateFlipType[9]
					{
						RotateFlipType.RotateNoneFlipNone,
						RotateFlipType.RotateNoneFlipNone,
						RotateFlipType.RotateNoneFlipX,
						RotateFlipType.Rotate180FlipNone,
						RotateFlipType.Rotate180FlipX,
						RotateFlipType.Rotate90FlipX,
						RotateFlipType.Rotate90FlipNone,
						RotateFlipType.Rotate270FlipX,
						RotateFlipType.Rotate270FlipNone
					};
					if (num >= 1 && num <= 8)
					{
						image.RotateFlip(array[num]);
					}
				}
			}
			catch (ArgumentException)
			{
			}
			return new Bitmap(image);
		}
	}
}
