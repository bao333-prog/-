using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading;

internal static class AppRuntime
{
	private static string cached;

	internal static string Prepare()
	{
		if (cached != null)
		{
			return cached;
		}
		lock (typeof(AppRuntime))
		{
			string text = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OvenDeskBoard");
			string text2 = Path.Combine(text, "CameraOnly-20261205-v1");
			using (Mutex mutex = new Mutex(false, "Local\\OvenDeskBoardCameraOnly20261205v1"))
			{
				bool flag;
				try
				{
					flag = mutex.WaitOne(120000);
				}
				catch (AbandonedMutexException)
				{
					flag = true;
				}
				if (!flag)
				{
					throw new IOException("摄像头组件正在初始化，请稍后重试。");
				}
				try
				{
					if (!File.Exists(Path.Combine(text2, "ready.txt")))
					{
						Directory.CreateDirectory(text);
						Directory.CreateDirectory(text2);
						using (Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("Board.CameraRuntime.zip"))
						{
							using (ZipArchive zipArchive = new ZipArchive(stream, ZipArchiveMode.Read))
							{
								foreach (ZipArchiveEntry entry in zipArchive.Entries)
								{
									if (!entry.FullName.EndsWith("/"))
									{
										string fullPath = Path.GetFullPath(Path.Combine(text2, entry.FullName.Replace('/', Path.DirectorySeparatorChar)));
										if (!fullPath.StartsWith(Path.GetFullPath(text2) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
										{
											throw new IOException("Invalid runtime path.");
										}
										Directory.CreateDirectory(Path.GetDirectoryName(fullPath));
										entry.ExtractToFile(fullPath, true);
									}
								}
							}
						}
						File.WriteAllText(Path.Combine(text2, "ready.txt"), "Camera capture and image decode only. No food model.");
					}
				}
				finally
				{
					mutex.ReleaseMutex();
				}
			}
			cached = text2;
			return cached;
		}
	}

	internal static Bitmap Tile(Image image)
	{
		Bitmap bitmap = new Bitmap(224, 224, PixelFormat.Format24bppRgb);
		double num = 224.0 / (double)Math.Max(image.Width, image.Height);
		int num2 = Math.Max(1, (int)Math.Round((double)image.Width * num, MidpointRounding.AwayFromZero));
		int num3 = Math.Max(1, (int)Math.Round((double)image.Height * num, MidpointRounding.AwayFromZero));
		using (Graphics graphics = Graphics.FromImage(bitmap))
		{
			graphics.Clear(Color.White);
			graphics.InterpolationMode = InterpolationMode.HighQualityBicubic;
			graphics.PixelOffsetMode = PixelOffsetMode.HighQuality;
			using (ImageAttributes imageAttributes = new ImageAttributes())
			{
				imageAttributes.SetWrapMode(WrapMode.TileFlipXY);
				graphics.DrawImage(image, new Rectangle((224 - num2) / 2, (224 - num3) / 2, num2, num3), 0, 0, image.Width, image.Height, GraphicsUnit.Pixel, imageAttributes);
				return bitmap;
			}
		}
	}

	internal static byte[] Pixels(Bitmap tile)
	{
		byte[] array = new byte[150528];
		int i = 0;
		int num = 0;
		for (; i < 224; i++)
		{
			for (int j = 0; j < 224; j++)
			{
				Color pixel = tile.GetPixel(j, i);
				array[num++] = pixel.R;
				array[num++] = pixel.G;
				array[num++] = pixel.B;
			}
		}
		return array;
	}
}
