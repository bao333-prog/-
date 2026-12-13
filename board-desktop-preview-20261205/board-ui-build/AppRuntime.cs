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
        if (cached != null) return cached;
        lock (typeof(AppRuntime))
        {
            string parent = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OvenDeskBoard");
            string root = Path.Combine(parent, "CameraOnly-20261205-v1");
            using (var mutex = new Mutex(false, "Local\\OvenDeskBoardCameraOnly20261205v1"))
            {
                bool acquired;
                try { acquired = mutex.WaitOne(120000); } catch (AbandonedMutexException) { acquired=true; }
                if (!acquired) throw new IOException("摄像头组件正在初始化，请稍后重试。");
                try
                {
                    if (!File.Exists(Path.Combine(root,"ready.txt")))
                    {
                        Directory.CreateDirectory(parent);
                        Directory.CreateDirectory(root);
                        using (var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("Board.CameraRuntime.zip"))
                        using (var zip = new ZipArchive(stream, ZipArchiveMode.Read))
                        foreach (var entry in zip.Entries)
                        {
                            if (entry.FullName.EndsWith("/")) continue;
                            string target=Path.GetFullPath(Path.Combine(root,entry.FullName.Replace('/',Path.DirectorySeparatorChar)));
                            if(!target.StartsWith(Path.GetFullPath(root)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)) throw new IOException("Invalid runtime path.");
                            Directory.CreateDirectory(Path.GetDirectoryName(target));
                            entry.ExtractToFile(target,true);
                        }
                        // All processes hold the mutex until every file is installed; a failed
                        // first extraction can be resumed by overwriting the incomplete cache.
                        File.WriteAllText(Path.Combine(root,"ready.txt"), "Camera capture and image decode only. No food model.");
                    }
                }
                finally { mutex.ReleaseMutex(); }
            }
            cached=root;
            return cached;
        }
    }
    internal static Bitmap Tile(Image image)
    {
        var tile=new Bitmap(224,224,PixelFormat.Format24bppRgb);
        double scale=224.0/Math.Max(image.Width,image.Height);
        int w=Math.Max(1,(int)Math.Round(image.Width*scale,MidpointRounding.AwayFromZero));
        int h=Math.Max(1,(int)Math.Round(image.Height*scale,MidpointRounding.AwayFromZero));
        using (var g=Graphics.FromImage(tile))
        {
            g.Clear(Color.White);
            g.InterpolationMode=InterpolationMode.HighQualityBicubic;
            g.PixelOffsetMode=PixelOffsetMode.HighQuality;
            using (var attrs=new ImageAttributes())
            {
                attrs.SetWrapMode(WrapMode.TileFlipXY);
                g.DrawImage(image,new Rectangle((224-w)/2,(224-h)/2,w,h),0,0,image.Width,image.Height,GraphicsUnit.Pixel,attrs);
            }
        }
        return tile;
    }
    internal static byte[] Pixels(Bitmap tile)
    {
        var pixels=new byte[224*224*3];
        for(int y=0,j=0;y<224;y++) for(int x=0;x<224;x++)
        {
            Color c=tile.GetPixel(x,y); pixels[j++]=c.R; pixels[j++]=c.G; pixels[j++]=c.B;
        }
        return pixels;
    }
}
